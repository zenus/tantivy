use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VectorDType {
    #[default]
    F32,
}

impl VectorDType {
    /// Every dtype. The match fails to compile for a variant missing from the list.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 1] = match Self::F32 {
        Self::F32 => [Self::F32],
    };

    pub fn size_bytes(self) -> usize {
        match self {
            VectorDType::F32 => 4,
        }
    }
}

/// Distance / similarity metric used when ranking vector field values.
///
/// All metrics are presented to callers in a "higher is better" orientation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    L2,
    #[default]
    Cosine,
    Dot,
}

impl Metric {
    /// Every metric. The match fails to compile for a variant missing from the list.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 3] = match Self::L2 {
        Self::L2 | Self::Cosine | Self::Dot => [Self::L2, Self::Cosine, Self::Dot],
    };

    /// Whether scores are negated squared distances, which depend on where the query sits and not
    /// only on its direction and scale.
    pub(crate) fn scores_by_distance(self) -> bool {
        match self {
            Metric::L2 => true,
            Metric::Cosine | Metric::Dot => false,
        }
    }

    /// Whether clustering groups vectors by direction (angular k-means) rather than by position.
    pub(crate) fn clusters_by_angle(self) -> bool {
        match self {
            Metric::Cosine | Metric::Dot => true,
            Metric::L2 => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct VectorOptions {
    indexed: bool,
    fast: bool,
    dim: usize,
    dtype: VectorDType,
    metric: Metric,
}

impl VectorOptions {

    pub fn new(dim: usize, metric: Metric) -> VectorOptions {
        VectorOptions {
            indexed: false,
            fast: false,
            dim,
            dtype: VectorDType::F32,
            metric,
        }
    }

    pub fn set_indexed(mut self) -> Self {
        self.indexed = true;
        self
    }

    pub fn set_fast(mut self) -> Self {
        self.fast = true;
        self
    }

    pub fn with_dim(mut self, dim: usize) -> Self {
        self.dim = dim;
        self
    }

    pub fn with_metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }

    #[inline]
    pub fn is_fast(&self) -> bool {
        self.fast
    }

    #[inline]
    pub fn is_indexed(&self) -> bool {
        self.indexed
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn dtype(&self) -> VectorDType {
        self.dtype
    }

    #[inline]
    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn with_dtype(mut self, dtype: VectorDType) -> VectorOptions {
        self.dtype = dtype;
        self
    }

    #[inline]
    pub fn bytes_per_vector(&self) -> usize {
        self.dim * self.dtype.size_bytes()
    }

    /// Whether this field's rows are stored at unit L2 norm, normalized when they are added
    /// (see `vector::distance::maybe_normalize_bytes`).
    pub fn needs_normalization(&self) -> bool {
        Self::normalizes(self.dtype, self.metric)
    }

    /// Whether vectors of `dtype` under `metric` are stored and scored at unit L2 norm. Every
    /// `(dtype, metric)` pair is listed, so a new variant must decide here.
    pub(crate) fn normalizes(dtype: VectorDType, metric: Metric) -> bool {
        match (dtype, metric) {
            (VectorDType::F32, Metric::Cosine) => true,
            (VectorDType::F32, Metric::L2 | Metric::Dot) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::schema::{Schema, VectorOptions};

    #[test]
    fn test_vector_field_schema_round_trip() {
        let mut schema_builder = Schema::builder();
        let options =  VectorOptions::default().with_dim(128);
        schema_builder.add_vector_field("embedding", options);
        let schema = schema_builder.build();

        let schema_json = serde_json::to_string_pretty(&schema).unwrap();
        let expected = r#"[
  {
    "name": "embedding",
    "type": "vector",
    "options": {
      "indexed": true,
      "fast": true,
      "dim": 128,
      "dtype": "f32",
      "metric": "cosine"
    }
  }
]"#;
        assert_eq!(schema_json, expected);

        let deserialized: Schema = serde_json::from_str(expected).unwrap();
        assert_eq!(schema, deserialized);
    }
}

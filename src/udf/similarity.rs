use std::sync::Arc;
use std::sync::OnceLock;
use datafusion::logical_expr::{ScalarUDFImpl, Signature, Volatility, ScalarFunctionArgs, ColumnarValue};
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::array::{
    Array, ArrayRef, StringArray, LargeStringArray, Float64Builder,
    Int64Builder, Date32Array, Date64Array, TimestampNanosecondArray,
    TimestampMillisecondArray, TimestampMicrosecondArray, TimestampSecondArray,
    Decimal128Array,
};
use datafusion::common::{Result, DataFusionError, ScalarValue};

// Helper: Extract a string value at `index` from a `ColumnarValue`
fn get_string_value(col: &ColumnarValue, index: usize) -> Option<&str> {
    match col {
        ColumnarValue::Scalar(s) => match s {
            ScalarValue::Utf8(opt) => opt.as_deref(),
            ScalarValue::LargeUtf8(opt) => opt.as_deref(),
            _ => None,
        },
        ColumnarValue::Array(arr) => {
            if let Some(string_arr) = arr.as_any().downcast_ref::<StringArray>() {
                if string_arr.is_valid(index) {
                    Some(string_arr.value(index))
                } else {
                    None
                }
            } else if let Some(large_string_arr) = arr.as_any().downcast_ref::<LargeStringArray>() {
                if large_string_arr.is_valid(index) {
                    Some(large_string_arr.value(index))
                } else {
                    None
                }
            } else {
                None
            }
        }
    }
}

// Helper: Extract epoch days from a Date or Timestamp ColumnarValue
fn get_epoch_days(col: &ColumnarValue, index: usize) -> Option<i64> {
    match col {
        ColumnarValue::Scalar(s) => match s {
            ScalarValue::Date32(opt) => opt.map(|v| v as i64),
            ScalarValue::Date64(opt) => opt.map(|v| v / (24 * 60 * 60 * 1000)),
            ScalarValue::TimestampNanosecond(opt, _) => opt.map(|v| v / (24 * 60 * 60 * 1_000_000_000)),
            ScalarValue::TimestampMillisecond(opt, _) => opt.map(|v| v / (24 * 60 * 60 * 1_000)),
            ScalarValue::TimestampMicrosecond(opt, _) => opt.map(|v| v / (24 * 60 * 60 * 1_000_000)),
            ScalarValue::TimestampSecond(opt, _) => opt.map(|v| v / (24 * 60 * 60)),
            _ => None,
        },
        ColumnarValue::Array(arr) => {
            if let Some(d32) = arr.as_any().downcast_ref::<Date32Array>() {
                if d32.is_valid(index) { Some(d32.value(index) as i64) } else { None }
            } else if let Some(d64) = arr.as_any().downcast_ref::<Date64Array>() {
                if d64.is_valid(index) { Some(d64.value(index) / (24 * 60 * 60 * 1000)) } else { None }
            } else if let Some(ts_ns) = arr.as_any().downcast_ref::<TimestampNanosecondArray>() {
                if ts_ns.is_valid(index) { Some(ts_ns.value(index) / (24 * 60 * 60 * 1_000_000_000)) } else { None }
            } else if let Some(ts_ms) = arr.as_any().downcast_ref::<TimestampMillisecondArray>() {
                if ts_ms.is_valid(index) { Some(ts_ms.value(index) / (24 * 60 * 60 * 1_000)) } else { None }
            } else if let Some(ts_us) = arr.as_any().downcast_ref::<TimestampMicrosecondArray>() {
                if ts_us.is_valid(index) { Some(ts_us.value(index) / (24 * 60 * 60 * 1_000_000)) } else { None }
            } else if let Some(ts_s) = arr.as_any().downcast_ref::<TimestampSecondArray>() {
                if ts_s.is_valid(index) { Some(ts_s.value(index) / (24 * 60 * 60)) } else { None }
            } else {
                None
            }
        }
    }
}

// Helper: Extract a scalar integer limit
fn get_scalar_int(col: &ColumnarValue) -> Option<i64> {
    match col {
        ColumnarValue::Scalar(s) => match s {
            ScalarValue::Int64(opt) => *opt,
            ScalarValue::Int32(opt) => opt.map(|v| v as i64),
            ScalarValue::Int16(opt) => opt.map(|v| v as i64),
            ScalarValue::Int8(opt) => opt.map(|v| v as i64),
            _ => None,
        },
        _ => None,
    }
}

// Helper: Extract Decimal i128 value from a ColumnarValue
fn get_decimal_value(col: &ColumnarValue, index: usize) -> Option<i128> {
    match col {
        ColumnarValue::Scalar(s) => match s {
            ScalarValue::Decimal128(opt, _, _) => *opt,
            _ => None,
        },
        ColumnarValue::Array(arr) => {
            if let Some(dec) = arr.as_any().downcast_ref::<Decimal128Array>() {
                if dec.is_valid(index) {
                    Some(dec.value(index))
                } else {
                    None
                }
            } else {
                None
            }
        }
    }
}

// --- Jaro-Winkler Similarity UDF ---

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JaroWinklerSimUDF;

impl ScalarUDFImpl for JaroWinklerSimUDF {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn name(&self) -> &str {
        "jaro_winkler_sim"
    }

    fn signature(&self) -> &Signature {
        static SIGNATURE: OnceLock<Signature> = OnceLock::new();
        SIGNATURE.get_or_init(|| {
            Signature::any(2, Volatility::Immutable)
        })
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() != 2 {
            return Err(DataFusionError::Execution("jaro_winkler_sim requires 2 arguments".to_string()));
        }
        let v1 = &args.args[0];
        let v2 = &args.args[1];

        let num_rows = match (v1, v2) {
            (ColumnarValue::Array(a), _) => a.len(),
            (_, ColumnarValue::Array(a)) => a.len(),
            _ => 1,
        };

        if let (ColumnarValue::Scalar(s1), ColumnarValue::Scalar(s2)) = (v1, v2) {
            let str1 = s1.to_string();
            let str2 = s2.to_string();
            let sim = strsim::jaro_winkler(&str1, &str2);
            return Ok(ColumnarValue::Scalar(ScalarValue::Float64(Some(sim))));
        }

        let mut builder = Float64Builder::with_capacity(num_rows);
        for i in 0..num_rows {
            let val1 = get_string_value(v1, i);
            let val2 = get_string_value(v2, i);
            if let (Some(str1), Some(str2)) = (val1, val2) {
                builder.append_value(strsim::jaro_winkler(str1, str2));
            } else {
                builder.append_null();
            }
        }

        Ok(ColumnarValue::Array(Arc::new(builder.finish()) as ArrayRef))
    }
}

// --- Levenshtein Distance UDF ---

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LevenshteinDistUDF;

impl ScalarUDFImpl for LevenshteinDistUDF {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn name(&self) -> &str {
        "levenshtein_dist"
    }

    fn signature(&self) -> &Signature {
        static SIGNATURE: OnceLock<Signature> = OnceLock::new();
        SIGNATURE.get_or_init(|| {
            Signature::any(2, Volatility::Immutable)
        })
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() != 2 {
            return Err(DataFusionError::Execution("levenshtein_dist requires 2 arguments".to_string()));
        }
        let v1 = &args.args[0];
        let v2 = &args.args[1];

        let num_rows = match (v1, v2) {
            (ColumnarValue::Array(a), _) => a.len(),
            (_, ColumnarValue::Array(a)) => a.len(),
            _ => 1,
        };

        if let (ColumnarValue::Scalar(s1), ColumnarValue::Scalar(s2)) = (v1, v2) {
            let str1 = s1.to_string();
            let str2 = s2.to_string();
            let dist = strsim::levenshtein(&str1, &str2) as i64;
            return Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(dist))));
        }

        let mut builder = Int64Builder::with_capacity(num_rows);
        for i in 0..num_rows {
            let val1 = get_string_value(v1, i);
            let val2 = get_string_value(v2, i);
            if let (Some(str1), Some(str2)) = (val1, val2) {
                builder.append_value(strsim::levenshtein(str1, str2) as i64);
            } else {
                builder.append_null();
            }
        }

        Ok(ColumnarValue::Array(Arc::new(builder.finish()) as ArrayRef))
    }
}

// --- Date Window Proximity UDF ---
// Computes: 1.0 - (abs(date1 - date2) / max_days) bounded to [0, 1]

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DateWindowScoreUDF;

impl ScalarUDFImpl for DateWindowScoreUDF {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn name(&self) -> &str {
        "date_window_score"
    }

    fn signature(&self) -> &Signature {
        static SIGNATURE: OnceLock<Signature> = OnceLock::new();
        SIGNATURE.get_or_init(|| {
            Signature::any(3, Volatility::Immutable)
        })
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() != 3 {
            return Err(DataFusionError::Execution("date_window_score requires 3 arguments".to_string()));
        }
        let v1 = &args.args[0];
        let v2 = &args.args[1];
        let v3 = &args.args[2]; // max_days

        let max_days = get_scalar_int(v3)
            .ok_or_else(|| DataFusionError::Execution("max_days must be a scalar integer".to_string()))?;

        if max_days <= 0 {
            return Err(DataFusionError::Execution("max_days must be greater than 0".to_string()));
        }

        let num_rows = match (v1, v2) {
            (ColumnarValue::Array(a), _) => a.len(),
            (_, ColumnarValue::Array(a)) => a.len(),
            _ => 1,
        };

        if let (ColumnarValue::Scalar(_), ColumnarValue::Scalar(_)) = (v1, v2) {
            let d1 = get_epoch_days(v1, 0);
            let d2 = get_epoch_days(v2, 0);
            if let (Some(days1), Some(days2)) = (d1, d2) {
                let diff = (days1 - days2).abs();
                let score = if diff >= max_days {
                    0.0
                } else {
                    1.0 - (diff as f64 / max_days as f64)
                };
                return Ok(ColumnarValue::Scalar(ScalarValue::Float64(Some(score))));
            } else {
                return Ok(ColumnarValue::Scalar(ScalarValue::Float64(None)));
            }
        }

        let mut builder = Float64Builder::with_capacity(num_rows);
        for i in 0..num_rows {
            let d1 = get_epoch_days(v1, i);
            let d2 = get_epoch_days(v2, i);
            if let (Some(days1), Some(days2)) = (d1, d2) {
                let diff = (days1 - days2).abs();
                let score = if diff >= max_days {
                    0.0
                } else {
                    1.0 - (diff as f64 / max_days as f64)
                };
                builder.append_value(score);
            } else {
                builder.append_null();
            }
        }

        Ok(ColumnarValue::Array(Arc::new(builder.finish()) as ArrayRef))
    }
}

// --- Amount Similarity UDF ---
// Checks if two decimal values are within an absolute tolerance in scale units

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AmountSimilarityUDF;

impl ScalarUDFImpl for AmountSimilarityUDF {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn name(&self) -> &str {
        "amount_similarity"
    }

    fn signature(&self) -> &Signature {
        static SIGNATURE: OnceLock<Signature> = OnceLock::new();
        SIGNATURE.get_or_init(|| {
            Signature::any(3, Volatility::Immutable)
        })
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() != 3 {
            return Err(DataFusionError::Execution("amount_similarity requires 3 arguments".to_string()));
        }
        let v1 = &args.args[0];
        let v2 = &args.args[1];
        let v3 = &args.args[2]; // tolerance (absolute diff)

        let tolerance = get_scalar_int(v3)
            .ok_or_else(|| DataFusionError::Execution("tolerance must be a scalar integer".to_string()))?;

        let num_rows = match (v1, v2) {
            (ColumnarValue::Array(a), _) => a.len(),
            (_, ColumnarValue::Array(a)) => a.len(),
            _ => 1,
        };

        if let (ColumnarValue::Scalar(_), ColumnarValue::Scalar(_)) = (v1, v2) {
            let val1 = get_decimal_value(v1, 0);
            let val2 = get_decimal_value(v2, 0);
            if let (Some(a1), Some(a2)) = (val1, val2) {
                let diff = (a1 - a2).abs();
                let score = if diff <= tolerance as i128 { 1.0 } else { 0.0 };
                return Ok(ColumnarValue::Scalar(ScalarValue::Float64(Some(score))));
            } else {
                return Ok(ColumnarValue::Scalar(ScalarValue::Float64(None)));
            }
        }

        let mut builder = Float64Builder::with_capacity(num_rows);
        for i in 0..num_rows {
            let val1 = get_decimal_value(v1, i);
            let val2 = get_decimal_value(v2, i);
            if let (Some(a1), Some(a2)) = (val1, val2) {
                let diff = (a1 - a2).abs();
                let score = if diff <= tolerance as i128 { 1.0 } else { 0.0 };
                builder.append_value(score);
            } else {
                builder.append_null();
            }
        }

        Ok(ColumnarValue::Array(Arc::new(builder.finish()) as ArrayRef))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::Field;
    use datafusion::config::ConfigOptions;

    #[test]
    fn test_jaro_winkler() {
        let udf = JaroWinklerSimUDF;
        let config = Arc::new(ConfigOptions::default());
        let args = ScalarFunctionArgs {
            args: vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("ACH DEP".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("ACH DEPOSIT".to_string()))),
            ],
            arg_fields: vec![
                Arc::new(Field::new("str1", DataType::Utf8, true)),
                Arc::new(Field::new("str2", DataType::Utf8, true)),
            ],
            config_options: config,
            number_rows: 1,
            return_field: Arc::new(Field::new("res", DataType::Float64, true)),
        };
        let res = udf.invoke_with_args(args).unwrap();
        if let ColumnarValue::Scalar(ScalarValue::Float64(Some(val))) = res {
            assert!(val > 0.8 && val < 1.0);
        } else {
            panic!("Expected scalar float");
        }
    }

    #[test]
    fn test_levenshtein() {
        let udf = LevenshteinDistUDF;
        let config = Arc::new(ConfigOptions::default());
        let args = ScalarFunctionArgs {
            args: vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("kitten".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("sitting".to_string()))),
            ],
            arg_fields: vec![
                Arc::new(Field::new("str1", DataType::Utf8, true)),
                Arc::new(Field::new("str2", DataType::Utf8, true)),
            ],
            config_options: config,
            number_rows: 1,
            return_field: Arc::new(Field::new("res", DataType::Int64, true)),
        };
        let res = udf.invoke_with_args(args).unwrap();
        if let ColumnarValue::Scalar(ScalarValue::Int64(Some(val))) = res {
            assert_eq!(val, 3);
        } else {
            panic!("Expected scalar int");
        }
    }
}

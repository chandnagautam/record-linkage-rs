use std::sync::Arc;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use datafusion::error::{Result, DataFusionError};
use datafusion::logical_expr::{
    AggregateUDFImpl, Signature, Volatility, Accumulator
};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::array::{
    Array, ArrayRef, Decimal128Array, ListArray, StringArray, LargeStringArray, StringViewArray,
};
use datafusion::common::ScalarValue;

// Helper to extract string slice from Utf8, LargeUtf8, or StringView arrays
fn get_string_at(array: &ArrayRef, index: usize) -> Option<&str> {
    if let Some(arr) = array.as_any().downcast_ref::<StringArray>() {
        if arr.is_valid(index) { Some(arr.value(index)) } else { None }
    } else if let Some(arr) = array.as_any().downcast_ref::<LargeStringArray>() {
        if arr.is_valid(index) { Some(arr.value(index)) } else { None }
    } else if let Some(arr) = array.as_any().downcast_ref::<StringViewArray>() {
        if arr.is_valid(index) { Some(arr.value(index)) } else { None }
    } else {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DecimalSubsetMatcherUDAF {
    pub max_k: usize,
    pub timeout_millis: u64,
}

impl DecimalSubsetMatcherUDAF {
    pub fn new(max_k: usize, timeout_millis: u64) -> Self {
        Self {
            max_k,
            timeout_millis,
        }
    }
}

impl AggregateUDFImpl for DecimalSubsetMatcherUDAF {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn name(&self) -> &str {
        "decimal_subset_matcher"
    }

    fn signature(&self) -> &Signature {
        static SIGNATURE: OnceLock<Signature> = OnceLock::new();
        SIGNATURE.get_or_init(|| {
            // Args: transaction_id (Utf8/LargeUtf8), amount (Decimal128), target_balance (Decimal128)
            Signature::any(3, Volatility::Immutable)
        })
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        // Returns a List of Utf8 transaction IDs
        Ok(DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))))
    }

    fn accumulator(&self, _acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(DecimalSubsetAccumulator {
            transaction_ids: Vec::new(),
            amounts: Vec::new(),
            target_balance: 0,
            max_k: self.max_k,
            timeout: Duration::from_millis(self.timeout_millis),
        }))
    }

    fn state_fields(&self, _args: StateFieldsArgs) -> Result<Vec<Arc<Field>>> {
        Ok(vec![
            // transaction_ids: List of String
            Arc::new(Field::new("transaction_ids", DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))), true)),
            // amounts: List of Decimal128
            Arc::new(Field::new("amounts", DataType::List(Arc::new(Field::new("item", DataType::Decimal128(38, 2), true))), true)),
            // target_balance: Decimal128
            Arc::new(Field::new("target_balance", DataType::Decimal128(38, 2), true)),
        ])
    }
}

#[derive(Debug)]
struct DecimalSubsetAccumulator {
    transaction_ids: Vec<String>,
    amounts: Vec<i128>,
    target_balance: i128,
    max_k: usize,
    timeout: Duration,
}

impl Accumulator for DecimalSubsetAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }

        let id_array = &values[0];
        
        let amts = values[1].as_any().downcast_ref::<Decimal128Array>()
            .ok_or_else(|| DataFusionError::Execution("Amount column is not Decimal128Array".to_string()))?;
        
        let targets = values[2].as_any().downcast_ref::<Decimal128Array>()
            .ok_or_else(|| DataFusionError::Execution("Target column is not Decimal128Array".to_string()))?;

        for i in 0..amts.len() {
            if let Some(id_val) = get_string_at(id_array, i) {
                self.transaction_ids.push(id_val.to_string());
                self.amounts.push(amts.value(i));
                self.target_balance = targets.value(i);
            }
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let start_time = Instant::now();
        let mut best_subset: Vec<String> = Vec::new();
        let mut min_diff = i128::MAX;

        // Perform exact branch-and-bound search
        self.backtrack(
            0,
            0,
            &mut Vec::new(),
            &mut best_subset,
            &mut min_diff,
            start_time,
        );

        // Build ListArray for the result
        let ids_arr = Arc::new(StringArray::from(best_subset)) as ArrayRef;
        let field = Arc::new(Field::new("item", DataType::Utf8, true));
        let offsets = OffsetBuffer::from_lengths(vec![ids_arr.len()]);
        let list_array = ListArray::new(field, offsets, ids_arr, None);

        Ok(ScalarValue::List(Arc::new(list_array)))
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        // Serialize transaction_ids list
        let ids_arr = Arc::new(StringArray::from(self.transaction_ids.clone())) as ArrayRef;
        let ids_field = Arc::new(Field::new("item", DataType::Utf8, true));
        let ids_offsets = OffsetBuffer::from_lengths(vec![ids_arr.len()]);
        let ids_list_array = ListArray::new(ids_field, ids_offsets, ids_arr, None);
        let ids_list = ScalarValue::List(Arc::new(ids_list_array));

        // Serialize amounts list
        let raw_amts = Decimal128Array::from(self.amounts.clone());
        let amts_arr = Arc::new(raw_amts.with_precision_and_scale(38, 2)?) as ArrayRef;
        let amts_field = Arc::new(Field::new("item", DataType::Decimal128(38, 2), true));
        let amts_offsets = OffsetBuffer::from_lengths(vec![amts_arr.len()]);
        let amts_list_array = ListArray::new(amts_field, amts_offsets, amts_arr, None);
        let amts_list = ScalarValue::List(Arc::new(amts_list_array));

        let target_val = ScalarValue::Decimal128(Some(self.target_balance), 38, 2);

        Ok(vec![ids_list, amts_list, target_val])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        if states.is_empty() {
            return Ok(());
        }

        let ids_list = states[0].as_any().downcast_ref::<ListArray>()
            .ok_or_else(|| DataFusionError::Execution("Failed to downcast serialized transaction IDs".to_string()))?;
        let amounts_list = states[1].as_any().downcast_ref::<ListArray>()
            .ok_or_else(|| DataFusionError::Execution("Failed to downcast serialized amounts".to_string()))?;
        let targets = states[2].as_any().downcast_ref::<Decimal128Array>()
            .ok_or_else(|| DataFusionError::Execution("Failed to downcast serialized targets".to_string()))?;

        for i in 0..ids_list.len() {
            if ids_list.is_valid(i) {
                let ids_array = ids_list.value(i);
                for j in 0..ids_array.len() {
                    if let Some(id_val) = get_string_at(&ids_array, j) {
                        self.transaction_ids.push(id_val.to_string());
                    }
                }
            }
            if amounts_list.is_valid(i) {
                let amounts_array = amounts_list.value(i);
                let amounts_dec = amounts_array.as_any().downcast_ref::<Decimal128Array>().unwrap();
                for j in 0..amounts_dec.len() {
                    if amounts_dec.is_valid(j) {
                        self.amounts.push(amounts_dec.value(j));
                    }
                }
            }
            if targets.is_valid(i) {
                self.target_balance = targets.value(i);
            }
        }
        Ok(())
    }

    fn size(&self) -> usize {
        self.amounts.len() * std::mem::size_of::<i128>() + self.transaction_ids.len() * 32
    }
}

impl DecimalSubsetAccumulator {
    fn backtrack(
        &self,
        start_idx: usize,
        current_sum: i128,
        current_subset: &mut Vec<usize>,
        best_subset: &mut Vec<String>,
        min_diff: &mut i128,
        start_time: Instant,
    ) {
        if start_time.elapsed() > self.timeout || current_subset.len() > self.max_k {
            return;
        }

        let diff = (current_sum - self.target_balance).abs();
        if diff < *min_diff {
            *min_diff = diff;
            *best_subset = current_subset.iter().map(|&idx| self.transaction_ids[idx].clone()).collect();
        }

        // Exact match found!
        if diff == 0 {
            return;
        }

        for i in start_idx..self.amounts.len() {
            current_subset.push(i);
            self.backtrack(
                i + 1,
                current_sum + self.amounts[i],
                current_subset,
                best_subset,
                min_diff,
                start_time,
            );
            current_subset.pop();
            
            if *min_diff == 0 {
                return;
            }
        }
    }
}

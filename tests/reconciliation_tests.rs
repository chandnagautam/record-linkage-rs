use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;
use tempfile::TempDir;

use datafusion::prelude::*;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::array::{
    Array, ArrayRef, ListArray, StringArray, Decimal128Array, RecordBatch,
};
use datafusion::parquet::arrow::arrow_writer::ArrowWriter;

use record_linkage_rs::config::ExecutionConfig;
use record_linkage_rs::register_functions;
use record_linkage_rs::reconcile::aggregate::separate_groups;

fn write_parquet_file(
    path: PathBuf,
    schema: Arc<Schema>,
    batch: RecordBatch,
) {
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

#[tokio::test]
async fn test_reconciliation_integration_with_spilling() {
    let temp_dir = TempDir::new().unwrap();
    let line_items_path = temp_dir.path().join("line_items.parquet");
    let balances_path = temp_dir.path().join("balances.parquet");
    let spill_dir = temp_dir.path().join("spill");
    std::fs::create_dir(&spill_dir).unwrap();

    // 1. Define schemas
    let line_schema = Arc::new(Schema::new(vec![
        Field::new("account_id", DataType::Utf8, false),
        Field::new("period", DataType::Utf8, false),
        Field::new("transaction_id", DataType::Utf8, false),
        Field::new("amount", DataType::Decimal128(38, 2), false),
    ]));

    let balance_schema = Arc::new(Schema::new(vec![
        Field::new("account_id", DataType::Utf8, false),
        Field::new("period", DataType::Utf8, false),
        Field::new("net_change", DataType::Decimal128(38, 2), false),
    ]));

    // 2. Generate dataset: 15,000 balanced accounts to force spilling
    let mut accounts = Vec::new();
    let mut periods = Vec::new();
    let mut tx_ids = Vec::new();
    let mut amounts = Vec::new();

    for i in 0..15000 {
        let acc_id = format!("ACC_{:05}", i);
        accounts.push(acc_id);
        periods.push("2026-07".to_string());
        tx_ids.push(format!("tx_bal_{}", i));
        amounts.push(100);
    }

    // One unbalanced account with 6 line items
    let unbalanced_amounts = vec![100, 200, 300, 400, 500, 80];
    let unbalanced_txs = vec!["tx_unb_1", "tx_unb_2", "tx_unb_3", "tx_unb_4", "tx_unb_5", "tx_unb_disc"];
    for (amt, tx) in unbalanced_amounts.into_iter().zip(unbalanced_txs.into_iter()) {
        accounts.push("ACC_UNBALANCED".to_string());
        periods.push("2026-07".to_string());
        tx_ids.push(tx.to_string());
        amounts.push(amt);
    }

    let line_batch = RecordBatch::try_new(
        line_schema.clone(),
        vec![
            Arc::new(StringArray::from(accounts)) as ArrayRef,
            Arc::new(StringArray::from(periods)) as ArrayRef,
            Arc::new(StringArray::from(tx_ids)) as ArrayRef,
            Arc::new(Decimal128Array::from(amounts).with_precision_and_scale(38, 2).unwrap()) as ArrayRef,
        ],
    )
    .unwrap();

    write_parquet_file(line_items_path.clone(), line_schema, line_batch);

    // Generate Balances
    let mut bal_accounts = Vec::new();
    let mut bal_periods = Vec::new();
    let mut bal_net_changes = Vec::new();

    for i in 0..15000 {
        bal_accounts.push(format!("ACC_{:05}", i));
        bal_periods.push("2026-07".to_string());
        bal_net_changes.push(100);
    }

    // ACC_UNBALANCED target net change is 1500
    bal_accounts.push("ACC_UNBALANCED".to_string());
    bal_periods.push("2026-07".to_string());
    bal_net_changes.push(1500);

    let bal_batch = RecordBatch::try_new(
        balance_schema.clone(),
        vec![
            Arc::new(StringArray::from(bal_accounts)) as ArrayRef,
            Arc::new(StringArray::from(bal_periods)) as ArrayRef,
            Arc::new(Decimal128Array::from(bal_net_changes).with_precision_and_scale(38, 2).unwrap()) as ArrayRef,
        ],
    )
    .unwrap();

    write_parquet_file(balances_path.clone(), balance_schema, bal_batch);

    // 3. Configure DataFusion with a tight memory limit (2 MB) to trigger spilling
    let exec_config = ExecutionConfig {
        memory_limit_bytes: Some(5 * 1024 * 1024), // 5 MB memory limit
        temp_dirs: Some(vec![spill_dir]),
        spill_compression: Some("zstd".to_string()),
        max_temp_size: None,
        ballista_scheduler_url: None,
    };

    let ctx = exec_config.build_context().await.unwrap();
    register_functions(&ctx, 5, 10000); // max_k = 5

    // 4. Load DataFrames
    let line_items = ctx.read_parquet(line_items_path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
    let balances = ctx.read_parquet(balances_path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    // 5. Execute aggregate reconciliation separating groups
    let (balanced, unbalanced) = separate_groups(
        line_items.clone(),
        balances,
        "account_id",
        "period",
        "amount",
        "net_change",
    )
    .await
    .unwrap();

    let balanced_vec = balanced.collect().await.unwrap();
    let unbalanced_vec = unbalanced.clone().collect().await.unwrap();

    // Verify groups separation
    assert!(!balanced_vec.is_empty());
    assert_eq!(unbalanced_vec[0].num_rows(), 1);

    // 6. Execute subset matching on the unbalanced groups
    ctx.register_table("line_items", line_items.into_view()).unwrap();
    ctx.register_table("unbalanced_groups", unbalanced.into_view()).unwrap();

    let match_query = "SELECT 
            decimal_subset_matcher(l.transaction_id, l.amount, u.net_change) as matched_transaction_ids
         FROM line_items l
         INNER JOIN unbalanced_groups u
            ON l.account_id = u.account_id AND l.period = u.period
         GROUP BY l.account_id, l.period, u.net_change";

    let matches_df = ctx.sql(match_query).await.unwrap();
    let matches_batches = matches_df.collect().await.unwrap();

    // Verify results
    assert!(!matches_batches.is_empty());
    let list_arr = matches_batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();

    let val_arr = list_arr.value(0);
    let str_arr = val_arr.as_any().downcast_ref::<StringArray>().unwrap();
    let matched_ids: Vec<&str> = (0..str_arr.len())
        .filter(|&i| str_arr.is_valid(i))
        .map(|i| str_arr.value(i))
        .collect();

    // Must contain tx_unb_1 to tx_unb_5, but NOT tx_unb_disc
    assert!(matched_ids.contains(&"tx_unb_1"));
    assert!(matched_ids.contains(&"tx_unb_2"));
    assert!(matched_ids.contains(&"tx_unb_3"));
    assert!(matched_ids.contains(&"tx_unb_4"));
    assert!(matched_ids.contains(&"tx_unb_5"));
    assert!(!matched_ids.contains(&"tx_unb_disc"));
}

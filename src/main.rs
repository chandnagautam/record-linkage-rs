use std::path::PathBuf;
use clap::Parser;
use datafusion::prelude::*;
use datafusion::error::{Result, DataFusionError};
use record_linkage_rs::config::ExecutionConfig;
use record_linkage_rs::register_functions;
use record_linkage_rs::reconcile::aggregate::separate_groups;

#[derive(Parser, Debug)]
#[command(name = "record-linkage-reconciler", version = "0.1.0", about = "Reconcile GL balances and line items")]
struct Args {
    /// Path to GL line items file (CSV or Parquet)
    #[arg(long)]
    line_items: String,

    /// Path to GL balances file (CSV or Parquet)
    #[arg(long)]
    balances: String,

    /// Memory limit in bytes or string (e.g. 512MB, 2GB)
    #[arg(long)]
    memory_limit: Option<String>,

    /// Temporary directories to use for disk spilling
    #[arg(long)]
    temp_dir: Option<String>,

    /// Spill compression codec (uncompressed, lz4_frame, zstd)
    #[arg(long, default_value = "uncompressed")]
    spill_compression: String,

    /// Ballista Scheduler URL (optional)
    #[arg(long)]
    scheduler_url: Option<String>,

    /// Maximum subset size K for matching
    #[arg(long, default_value = "4")]
    max_k: usize,

    /// Timeout in milliseconds for subset matching per group
    #[arg(long, default_value = "5000")]
    timeout_ms: u64,

    /// Account column name in line items and balances
    #[arg(long, default_value = "account_id")]
    account_col: String,

    /// Period column name in line items and balances
    #[arg(long, default_value = "period")]
    period_col: String,

    /// Amount column name in line items
    #[arg(long, default_value = "amount")]
    amount_col: String,

    /// Net change column name in balances
    #[arg(long, default_value = "net_change")]
    net_change_col: String,

    /// Transaction ID column name in line items
    #[arg(long, default_value = "transaction_id")]
    tx_id_col: String,
}

fn parse_memory_limit(limit_str: &str) -> std::result::Result<usize, String> {
    let cleaned = limit_str.trim().to_uppercase();
    if cleaned.ends_with("GB") {
        let val: f64 = cleaned[..cleaned.len() - 2].parse().map_err(|e| format!("{}", e))?;
        Ok((val * 1024.0 * 1024.0 * 1024.0) as usize)
    } else if cleaned.ends_with("MB") {
        let val: f64 = cleaned[..cleaned.len() - 2].parse().map_err(|e| format!("{}", e))?;
        Ok((val * 1024.0 * 1024.0) as usize)
    } else if cleaned.ends_with("KB") {
        let val: f64 = cleaned[..cleaned.len() - 2].parse().map_err(|e| format!("{}", e))?;
        Ok((val * 1024.0) as usize)
    } else if cleaned.ends_with("B") {
        let val: usize = cleaned[..cleaned.len() - 1].parse().map_err(|e| format!("{}", e))?;
        Ok(val)
    } else {
        let val: usize = cleaned.parse().map_err(|e| format!("{}", e))?;
        Ok(val)
    }
}

async fn read_df(ctx: &SessionContext, path: &str) -> Result<DataFrame> {
    if path.ends_with(".parquet") {
        ctx.read_parquet(path, ParquetReadOptions::default()).await
    } else if path.ends_with(".csv") {
        ctx.read_csv(path, CsvReadOptions::default()).await
    } else {
        Err(DataFusionError::Plan(format!(
            "Unsupported file format for path: {}. Must be .parquet or .csv",
            path
        )))
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    // 1. Setup execution configuration
    let memory_limit_bytes = if let Some(ref limit_str) = args.memory_limit {
        Some(parse_memory_limit(limit_str).map_err(|e| DataFusionError::Plan(e))?)
    } else {
        None
    };

    let temp_dirs = args.temp_dir.map(|dir| vec![PathBuf::from(dir)]);

    let exec_config = ExecutionConfig {
        memory_limit_bytes,
        temp_dirs,
        spill_compression: Some(args.spill_compression.clone()),
        max_temp_size: None,
        ballista_scheduler_url: args.scheduler_url.clone(),
    };

    // 2. Build context and register functions
    let ctx = exec_config.build_context().await?;
    register_functions(&ctx, args.max_k, args.timeout_ms);

    println!("DataFusion/Ballista execution context initialized.");
    if let Some(limit) = memory_limit_bytes {
        println!("Memory limit: {} bytes", limit);
    }
    if let Some(ref url) = args.scheduler_url {
        println!("Connected to Ballista scheduler: {}", url);
    }

    // 3. Read input files
    println!("Loading datasets...");
    let line_items = read_df(&ctx, &args.line_items).await?;
    let balances = read_df(&ctx, &args.balances).await?;

    // 4. Run aggregate reconciliation separating groups
    println!("Reconciling totals...");
    let (balanced, unbalanced) = separate_groups(
        line_items.clone(),
        balances,
        &args.account_col,
        &args.period_col,
        &args.amount_col,
        &args.net_change_col,
    )
    .await?;

    println!("Total Reconciliation Results:");
    println!("----------------------------");
    println!("Balanced Groups count (Variance = 0):");
    balanced.clone().show_limit(10).await?;

    let unbalanced_count = unbalanced.clone().count().await?;
    println!("Unbalanced Groups count (Variance != 0): {}", unbalanced_count);
    if unbalanced_count > 0 {
        unbalanced.clone().show_limit(10).await?;

        // 5. Apply UDAF subset matching on unbalanced groups
        println!("\nRunning subset matching solver on unbalanced groups...");
        
        // Register temp views so we can execute SQL query
        ctx.register_table("line_items", line_items.into_view())?;
        ctx.register_table("unbalanced_groups", unbalanced.into_view())?;

        // Execute UDAF query: groups line items in unbalanced groups and finds matching subset
        let match_query = format!(
            "SELECT 
                l.{account_col}, 
                l.{period_col}, 
                u.{net_change_col},
                decimal_subset_matcher(l.{tx_id_col}, l.{amount_col}, u.{net_change_col}) as matched_transaction_ids
             FROM line_items l
             INNER JOIN unbalanced_groups u
                ON l.{account_col} = u.{account_col} AND l.{period_col} = u.{period_col}
             GROUP BY l.{account_col}, l.{period_col}, u.{net_change_col}",
            account_col = args.account_col,
            period_col = args.period_col,
            net_change_col = args.net_change_col,
            tx_id_col = args.tx_id_col,
            amount_col = args.amount_col,
        );

        let matches_df = ctx.sql(&match_query).await?;
        println!("Matching Transaction Subsets for Unbalanced Groups:");
        matches_df.show_limit(20).await?;
    } else {
        println!("All accounts are fully reconciled!");
    }

    Ok(())
}

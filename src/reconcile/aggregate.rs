use datafusion::prelude::*;
use datafusion::error::{Result, DataFusionError};
use datafusion::arrow::datatypes::DataType;
use datafusion::functions_aggregate::expr_fn::sum;

/// Aggregates GL line items and reconciles them against GL balances.
/// Separates the groups into (balanced_groups, unbalanced_groups).
/// 
/// Validates that both the `amount_col` and `net_change_col` columns are 
/// fixed-point decimal types (Decimal128 or Decimal256).
pub async fn separate_groups(
    line_items: DataFrame,
    balances: DataFrame,
    account_col: &str,
    period_col: &str,
    amount_col: &str,
    net_change_col: &str,
) -> Result<(DataFrame, DataFrame)> {
    // 1. Validate fixed-point Decimal representation
    let line_items_schema = line_items.schema();
    let balances_schema = balances.schema();

    let amount_field = line_items_schema.field_with_name(None, amount_col)?;
    let net_change_field = balances_schema.field_with_name(None, net_change_col)?;

    match (amount_field.data_type(), net_change_field.data_type()) {
        (DataType::Decimal128(_, _), DataType::Decimal128(_, _)) |
        (DataType::Decimal256(_, _), DataType::Decimal256(_, _)) => {
            // Valid fixed-point decimal types
        }
        _ => {
            return Err(DataFusionError::Plan(format!(
                "Amount columns must be fixed-point Decimal types. Found: amount={}, net_change={}",
                amount_field.data_type(),
                net_change_field.data_type()
            )));
        }
    }

    // Rename balances join columns to avoid qualified/unqualified duplicate field collisions
    let bal_account_col = format!("bal_{}", account_col);
    let bal_period_col = format!("bal_{}", period_col);
    
    let balances_renamed = balances
        .with_column_renamed(account_col, &bal_account_col)?
        .with_column_renamed(period_col, &bal_period_col)?;

    // 2. Aggregate line items by grouping columns (account and period)
    let aggregated_line_items = line_items
        .aggregate(
            vec![col(account_col), col(period_col)],
            vec![sum(col(amount_col)).alias("total_line_amount")],
        )?;

    // 3. Join aggregated line items with balances using renamed columns
    let reconciled = aggregated_line_items.join(
        balances_renamed,
        JoinType::Inner,
        &[account_col, period_col],
        &[&bal_account_col, &bal_period_col],
        None,
    )?;

    // 4. Calculate discrepancy variance
    let evaluated = reconciled.with_column(
        "variance",
        col(net_change_col).sub(col("total_line_amount")),
    )?;

    // 5. Separate balanced and unbalanced groups
    // A group is balanced if variance is exactly 0
    let balanced = evaluated.clone().filter(
        col("variance").eq(lit(0))
    )?;

    let unbalanced = evaluated.filter(
        col("variance").not_eq(lit(0))
    )?;

    Ok((balanced, unbalanced))
}

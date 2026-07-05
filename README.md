# Record Linkage and Transaction Reconciliation Engine

An agentic, high-precision record linkage and transaction reconciliation pipeline built on **Apache DataFusion** and **Ballista v53.0.0**. 

This system partitions ledger data into balanced and unbalanced groups, and then executes combinatorial subset-sum algorithms inside user-defined aggregate functions (UDAFs) to resolve discrepancies. It supports disk spilling to process datasets larger than memory limits.

---

## Features

### 🔍 Scalar UDF Similarity Metrics
*   `jaro_winkler_sim(str1, str2)`: Case-insensitive Jaro-Winkler string similarity with prefix bonus (returns `0.0` to `1.0`).
*   `levenshtein_dist(str1, str2)`: Standard Levenshtein edit distance between strings.
*   `date_window_score(date1, date2, max_days)`: Date proximity score normalized to `[0.0, 1.0]`.
*   `amount_similarity(amount1, amount2, tolerance)`: Fixed-point absolute difference matching.

### 🧮 Aggregate UDAF Solver
*   `decimal_subset_matcher(id, amount, target_balance)`: A user-defined aggregate function (UDAF) running a depth-first backtrack solver with depth boundaries (`max_k`) and execution timeout parameters.

### 💾 Memory & Disk Spilling Configuration
*   Uses a strict memory pool (e.g. `GreedyMemoryPool`) and spill directories to serialize intermediate states using Arrow IPC and zstd compression when memory limits are exceeded.

---

## SQL Usage Example

Below is a query demonstrating how to use the scalar similarity UDFs and the subset matcher UDAF together. This query performs:
1.  **Fuzzy String Matching**: Filters candidate entries using Jaro-Winkler.
2.  **Amount Match Filtering**: Eliminates candidates outside a specified tolerance threshold.
3.  **One-to-Many Combinatorial Matching**: Runs the backtracking solver to find the exact subset of ledger lines matching the bank deposit amount.

```sql
SELECT 
    b.bank_tx_id,
    b.account_id,
    b.period,
    b.deposit_amount AS target_deposit,
    -- UDAF: Finds the exact subset of filtered GL transaction IDs that sum to target_deposit
    decimal_subset_matcher(
        g.gl_tx_id, 
        g.amount, 
        b.deposit_amount
    ) AS matched_gl_transaction_ids
FROM bank_statement b
INNER JOIN gl_entries g
    ON b.account_id = g.account_id 
   AND b.period = g.period
WHERE 
    -- 1. Scalar UDF: Keep GL entries within $1.00 tolerance (100 units at scale 2) of expected reference amount
    amount_similarity(g.amount, g.expected_ref_amount, 100) = 1.0
    
    -- 2. Scalar UDF: Keep GL entries whose description matches the bank transaction with >= 85% similarity
    AND jaro_winkler_sim(g.description, b.description) >= 0.85
GROUP BY 
    b.bank_tx_id, 
    b.account_id, 
    b.period, 
    b.deposit_amount
```

---

## Build & Test Instructions

### Compilation
Build the project using Cargo:
```bash
cargo build --release
```

### Run Tests
To run the similarity unit tests and the memory-constrained spilling integration test:
```bash
cargo test
```

### CLI Ingestion Usage
To run the reconciliation CLI driver:
```bash
cargo run -- \
  --line-items path/to/line_items.parquet \
  --balances path/to/balances.parquet \
  --memory-limit 5MB \
  --temp-dir ./spill_temp \
  --spill-compression zstd \
  --max-k 5 \
  --timeout-ms 10000
```

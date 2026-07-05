pub mod config;
pub mod udf;
pub mod reconcile;

use datafusion::prelude::SessionContext;
use datafusion::logical_expr::{ScalarUDF, AggregateUDF};

/// Registers all custom record linkage UDFs and the subset matcher UDAF into the SessionContext.
pub fn register_functions(
    ctx: &SessionContext,
    max_k: usize,
    timeout_millis: u64,
) {
    // Register scalar UDFs
    ctx.register_udf(ScalarUDF::from(udf::similarity::JaroWinklerSimUDF));
    ctx.register_udf(ScalarUDF::from(udf::similarity::LevenshteinDistUDF));
    ctx.register_udf(ScalarUDF::from(udf::similarity::DateWindowScoreUDF));
    ctx.register_udf(ScalarUDF::from(udf::similarity::AmountSimilarityUDF));

    // Register subset matcher UDAF
    ctx.register_udaf(AggregateUDF::from(reconcile::linkage::DecimalSubsetMatcherUDAF::new(
        max_k,
        timeout_millis,
    )));
}

// The proof driver exposes only the specification comments to Verus.
// Cargo compiles these same function bodies, without a solver dependency.

pub fn fits(used: u64, extra: u64, limit: u64) -> bool
//% ensures result == (used as int + extra as int <= limit as int)
{
    used <= limit && extra <= limit - used
}

pub fn valid_span(start: u64, stop: u64, count: u64) -> bool
//% ensures result == (start < stop && stop <= count)
{
    start < stop && stop <= count
}

pub fn valid_range(left: u64, right: u64, capacity: u64, bytes: u64) -> bool
//% ensures result == (right <= capacity && left as int + bytes as int == right as int)
{
    left <= right && right <= capacity && right - left == bytes
}

pub fn product(a: u64, b: u64) -> Option<u64>
//% ensures match result {
//%     Some(v) => v as int == a as int * b as int,
//%     None => a as int * b as int > u64::MAX as int,
//% }
{
    a.checked_mul(b)
}

pub fn frame_size(rows: u64, cols: u64) -> Option<u64>
//% ensures match result {
//%     Some(v) => v > 0 && v as int == rows as int * cols as int * 4,
//%     None => rows == 0 || cols == 0 || rows as int * cols as int * 4 > u64::MAX as int,
//% }
{
    //% assert(rows as int * cols as int == 0 <==> (rows == 0 || cols == 0)) by (nonlinear_arith);
    match product(rows, cols) {
        Some(0) => None,
        Some(n) => product(n, 4),
        None => None,
    }
}

pub fn stage_matches(expected: u64, actual: u64, same_deployment: bool) -> bool
//% ensures result == (expected == actual && same_deployment)
{
    same_deployment && expected == actual
}

pub fn dispatch(remaining: u64, bound: bool, supplied: bool, allowed: bool) -> Option<u64>
//% ensures match result {
//%     Some(left) => allowed && bound == supplied && left as int + 1 == remaining as int,
//%     None => !allowed || bound != supplied || remaining == 0,
//% }
{
    if allowed && bound == supplied && remaining > 0 {
        Some(remaining - 1)
    } else {
        None
    }
}

pub fn disclose(active: bool, authorized: bool, complete: bool) -> bool
//% ensures result == (active && authorized && complete)
{
    active && authorized && complete
}

// Half-open ranges [0, first), ..., [last, count) form an ordered cover
// exactly when every successive boundary is internal and strictly increasing.
pub fn ordered_cuts(cuts: &[u64], count: u64) -> bool
//% ensures result == (count > 0 && forall|k: int| 0 <= k < cuts.len() ==>
//%     (0 < #[trigger] cuts@[k] < count && (k == 0 || cuts@[k-1] < cuts@[k])))
{
    let mut i: usize = 0;
    let mut start: u64 = 0;
    while i < cuts.len()
    //% invariant
    //%     i <= cuts.len(),
    //%     start == (if i == 0 { 0 } else { cuts@[i-1] }),
    //%     forall|k: int| 0 <= k < i ==> (0 < #[trigger] cuts@[k] < count && (k == 0 || cuts@[k-1] < cuts@[k])),
    //% decreases cuts.len() - i
    {
        let stop = cuts[i];
        if start >= stop || stop >= count {
            //% assert(!(0 < cuts@[i as int] < count && (i == 0 || cuts@[i-1] < cuts@[i as int])));
            return false;
        }
        start = stop;
        i += 1;
    }
    start < count
}

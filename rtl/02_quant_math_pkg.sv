package quant_math_pkg;
  import types_pkg::*;

  function automatic qint32_t sat_round_doubling_high_mul(qint32_t a, qint32_t b);
    qint64_t ab;
    qint64_t nudge;
    qint32_t res;
    if (a == 32'sh8000_0000 && b == 32'sh8000_0000) return 32'sh7FFF_FFFF;
    ab = qint64_t'(a) * qint64_t'(b);
    if (ab >= 0) nudge = 64'sd1 <<< 30;
    else         nudge = 64'sd1 - (64'sd1 <<< 30);
    res = qint32_t'((ab + nudge) >>> 31);
    return res;
  endfunction

  function automatic qint32_t rounding_divide_by_pot(qint32_t x, int exponent);
    qint32_t mask;
    qint32_t remainder;
    qint32_t threshold;
    qint32_t res;
    mask = qint32_t'((32'd1 << exponent) - 1);
    remainder = x & mask;
    threshold = qint32_t'((mask >>> 1) + (x < 0));
    res = x >>> exponent;
    if (remainder > threshold) res = res + 1;
    return res;
  endfunction

  function automatic qint32_t mult_by_quantized_multiplier(qint32_t x, qint32_t mult, int shift);
    qint32_t y;
    qint32_t xs;
    if (shift > 0) begin
      xs = qint32_t'(qint64_t'(x) * (64'sd1 <<< shift));
      return sat_round_doubling_high_mul(xs, mult);
    end else begin
      y = sat_round_doubling_high_mul(x, mult);
      if (shift < 0) return rounding_divide_by_pot(y, -shift);
      else return y;
    end
  endfunction

  function automatic qint8_t sat_int8(qint32_t x);
    if (x > 127)  return 8'sd127;
    if (x < -128) return -8'sd128;
    return qint8_t'(x[7:0]);
  endfunction
endpackage

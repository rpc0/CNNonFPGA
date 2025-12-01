module dense_int8_core #(
  parameter int IN_LEN  = 784,
  parameter int OUT_LEN = 10
) (
  input  logic clk,
  input  logic rst_n,
  input  logic start,

  input  types_pkg::qint8_t  in_vec [0:IN_LEN-1],

  // Weights are flattened IO (IN x OUT), so w_idx(i,oc)=i*OUT_LEN+oc
  input  types_pkg::qint8_t  w_mem  [0:IN_LEN*OUT_LEN-1],
  input  types_pkg::qint32_t b_mem  [0:OUT_LEN-1],

  input  types_pkg::qint32_t mult   [0:OUT_LEN-1],
  input  int signed          shift  [0:OUT_LEN-1],
  input  types_pkg::qint8_t  in_zp,
  input  types_pkg::qint8_t  out_zp,
  input  int signed          w_zp   [0:OUT_LEN-1],

  output types_pkg::qint8_t  out_vec [0:OUT_LEN-1],

  // critical: pred must not be 1-bit
  output logic [$clog2(OUT_LEN)-1:0] pred,
  output logic done
);
  import types_pkg::*;
  import quant_math_pkg::*;

  function automatic int w_idx(int i, int oc);
    return (i*OUT_LEN + oc);
  endfunction

  typedef enum logic [1:0] {S_IDLE, S_ACC, S_WRITE, S_DONE} state_t;
  state_t st;

  int oc;
  int i;
  qint32_t acc;

  // argmax tracking (must be wide types)
  int best_idx;
  int best_val; // signed int representation of int8 logit

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE;
      done <= 1'b0;
      oc <= 0;
      i  <= 0;
      acc <= 32'sd0;
      pred <= '0;
      best_idx <= 0;
      best_val <= -2147483648; // INT_MIN
    end else begin
      done <= 1'b0;

      case (st)
        S_IDLE: begin
          if (start) begin
            oc <= 0;
            i  <= 0;
            acc <= 32'sd0;
            best_idx <= 0;
            best_val <= -2147483648;
            st <= S_ACC;
          end
        end

        S_ACC: begin
          qint32_t prod;
          prod = qint32_t'(
            (qint32_t'($signed(in_vec[i])) - qint32_t'($signed(in_zp))) *
            (qint32_t'($signed(w_mem[w_idx(i, oc)])) - qint32_t'(w_zp[oc]))
          );

          acc <= qint32_t'(qint64_t'(acc) + qint64_t'(prod));

          if (i == IN_LEN-1) begin
            i <= 0;
            st <= S_WRITE;
          end else begin
            i <= i + 1;
          end
        end

        S_WRITE: begin
          qint32_t accb, scaled, with_zp;
          qint8_t outv;
          int outv_int;

          accb   = qint32_t'(qint64_t'(acc) + qint64_t'(b_mem[oc]));
          scaled = mult_by_quantized_multiplier(accb, mult[oc], shift[oc]);
          with_zp = qint32_t'(qint64_t'(scaled) + qint64_t'($signed(out_zp)));
          outv   = sat_int8(with_zp);

          out_vec[oc] <= outv;

          // argmax on signed logits
          outv_int = $signed(outv);
          if (oc == 0 || outv_int > best_val) begin
            best_val <= outv_int;
            best_idx <= oc;
          end

          // advance
          acc <= 32'sd0;

          if (oc == OUT_LEN-1) begin
            st <= S_DONE;
          end else begin
            oc <= oc + 1;
            st <= S_ACC;
          end
        end

        S_DONE: begin
          pred <= best_idx[$clog2(OUT_LEN)-1:0];
          done <= 1'b1;
          st <= S_IDLE;
        end
      endcase
    end
  end
endmodule

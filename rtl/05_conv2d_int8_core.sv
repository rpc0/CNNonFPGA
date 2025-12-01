module conv2d_int8_core #(
  parameter int H = 28,
  parameter int W = 28,
  parameter int IC = 1,
  parameter int OC = 8,
  parameter int K = 3,
  parameter int PAD = 1
) (
  input  logic clk,
  input  logic rst_n,
  input  logic start, // pulse
  input  types_pkg::qint8_t  in_mem  [0:H*W*IC-1],
  input  types_pkg::qint8_t  w_mem   [0:K*K*IC*OC-1],   // HWIO flattened: ky,kx,ic,oc
  input  types_pkg::qint32_t b_mem   [0:OC-1],
  input  types_pkg::qint32_t mult    [0:OC-1],
  input  int signed          shift   [0:OC-1],
  input  types_pkg::qint8_t  in_zp,
  input  types_pkg::qint8_t  out_zp,
  input  int signed          w_zp    [0:OC-1],
  input  logic relu_en,
  output types_pkg::qint8_t  out_mem [0:H*W*OC-1],
  output logic done
);
  import types_pkg::*;
  import quant_math_pkg::*;

  function automatic int in_idx(int y, int x, int c);
    return ((y*W + x) * IC + c);
  endfunction

  function automatic int out_idx(int y, int x, int c);
    return ((y*W + x) * OC + c);
  endfunction

  // HWIO flattened: ((((ky*K + kx)*IC + ic)*OC) + oc)
  function automatic int w_idx(int ky, int kx, int ic, int oc);
    return (((ky*K + kx)*IC + ic)*OC + oc);
  endfunction

  typedef enum logic [1:0] {S_IDLE, S_ACC, S_WRITE, S_DONE} state_t;
  state_t st;

  int oy, ox, oc, ky, kx, ic;
  qint32_t acc;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0;
      oy <= 0; ox <= 0; oc <= 0; ky <= 0; kx <= 0; ic <= 0;
      acc <= 32'sd0;
    end else begin
      done <= 1'b0;

      case (st)
        S_IDLE: begin
          if (start) begin
            oy <= 0; ox <= 0; oc <= 0; ky <= 0; kx <= 0; ic <= 0;
            acc <= 32'sd0;
            st <= S_ACC;
          end
        end

        S_ACC: begin
          int iy;
          int ix;
          qint8_t in_v;
          qint8_t w_v;
          qint32_t prod;

          iy = oy + ky - PAD;
          ix = ox + kx - PAD;

          if (iy >= 0 && iy < H && ix >= 0 && ix < W)
            in_v = in_mem[in_idx(iy, ix, ic)];
          else
            in_v = in_zp; // padding uses input zero_point

          w_v = w_mem[w_idx(ky, kx, ic, oc)];

          prod = qint32_t'(
            (qint32_t'(in_v) - qint32_t'(in_zp)) *
            (qint32_t'(w_v)  - qint32_t'(w_zp[oc]))
          );

          acc <= qint32_t'(qint64_t'(acc) + qint64_t'(prod));

          // advance inner loops
          if (ic == IC-1) begin
            ic <= 0;
            if (kx == K-1) begin
              kx <= 0;
              if (ky == K-1) begin
                ky <= 0;
                st <= S_WRITE;   // next cycle: write output for this (oy,ox,oc)
              end else begin
                ky <= ky + 1;
              end
            end else begin
              kx <= kx + 1;
            end
          end else begin
            ic <= ic + 1;
          end
        end

        S_WRITE: begin
          qint32_t accb, scaled, with_zp;
          qint8_t outv;

          // add bias
          accb = qint32_t'(qint64_t'(acc) + qint64_t'(b_mem[oc]));

          // requantize
          scaled = mult_by_quantized_multiplier(accb, mult[oc], shift[oc]);
          with_zp = qint32_t'(qint64_t'(scaled) + qint64_t'(out_zp));
          outv = sat_int8(with_zp);

          // relu clamp (TFLite style uses out_zp as threshold)
          if (relu_en && (outv < out_zp)) outv = out_zp;

          out_mem[out_idx(oy, ox, oc)] <= outv;

          // reset accumulator and kernel indices for next output
          acc <= 32'sd0;
          ky <= 0; kx <= 0; ic <= 0;

          // advance output indices and next state (FIX: do not overwrite S_DONE!)
          if (oc == OC-1) begin
            oc <= 0;
            if (ox == W-1) begin
              ox <= 0;
              if (oy == H-1) begin
                st <= S_DONE;
              end else begin
                oy <= oy + 1;
                st <= S_ACC;
              end
            end else begin
              ox <= ox + 1;
              st <= S_ACC;
            end
          end else begin
            oc <= oc + 1;
            st <= S_ACC;
          end
        end

        S_DONE: begin
          done <= 1'b1;
          st <= S_IDLE;
        end
      endcase
    end
  end
endmodule

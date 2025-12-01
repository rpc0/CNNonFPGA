module dense0 (
  input  logic clk,
  input  logic rst_n,
  input  logic start,
  input  types_pkg::qint8_t in_vec [0:model_params_pkg::FLAT_LEN-1],
  output types_pkg::qint8_t logits [0:model_params_pkg::DENSE_OUT-1],
  output logic [3:0] pred,
  output logic done
);
  import types_pkg::*;
  import model_params_pkg::*;

  localparam int WN = FLAT_LEN * DENSE_OUT;

  // ROMs
  qint8_t  w_mem [0:WN-1];
  qint32_t b_mem [0:DENSE_OUT-1];

  // Vivado-safe local arrays for params
  qint32_t  mult_l  [0:DENSE_OUT-1];
  int signed shift_l[0:DENSE_OUT-1];
  int signed w_zp_l [0:DENSE_OUT-1];

  initial begin : INIT_DENSE0
    $readmemh(DENSE0_W_MEMH, w_mem);
    $readmemh(DENSE0_B_MEMH, b_mem);

    for (int i = 0; i < DENSE_OUT; i++) begin
      mult_l[i]  = qint32_t'(DENSE0_MULT[i]);
      shift_l[i] = DENSE0_SHIFT[i];
      w_zp_l[i]  = DENSE0_W_ZP[i];
    end
  end

  dense_int8_core #(.IN_LEN(FLAT_LEN), .OUT_LEN(DENSE_OUT)) u (
    .clk(clk), .rst_n(rst_n), .start(start),
    .in_vec(in_vec),
    .w_mem(w_mem),
    .b_mem(b_mem),
    .mult(mult_l),
    .shift(shift_l),
    .in_zp(qint8_t'(POOL1_OUT_ZP)),
    .out_zp(qint8_t'(DENSE_OUT_ZP)),
    .w_zp(w_zp_l),
    .out_vec(logits),
    .pred(pred),
    .done(done)
  );
endmodule

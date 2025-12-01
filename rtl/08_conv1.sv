module conv1 (
  input  logic clk,
  input  logic rst_n,
  input  logic start,
  input  types_pkg::qint8_t  in_mem  [0:model_params_pkg::P0_H*model_params_pkg::P0_W*model_params_pkg::CONV0_OUT_C-1],
  output types_pkg::qint8_t  out_mem [0:model_params_pkg::C1_H*model_params_pkg::C1_W*model_params_pkg::CONV1_OUT_C-1],
  output logic done
);
  import types_pkg::*;
  import model_params_pkg::*;

  localparam int WN = K*K*CONV0_OUT_C*CONV1_OUT_C;

  // ROMs
  qint8_t  w_mem [0:WN-1];
  qint32_t b_mem [0:CONV1_OUT_C-1];

  // Vivado-safe local arrays for params
  qint32_t  mult_l  [0:CONV1_OUT_C-1];
  int signed shift_l[0:CONV1_OUT_C-1];
  int signed w_zp_l [0:CONV1_OUT_C-1];

  initial begin : INIT_CONV1
    $readmemh(CONV1_W_MEMH, w_mem);
    $readmemh(CONV1_B_MEMH, b_mem);

    for (int i = 0; i < CONV1_OUT_C; i++) begin
      mult_l[i]  = qint32_t'(CONV1_MULT[i]);
      shift_l[i] = CONV1_SHIFT[i];
      w_zp_l[i]  = CONV1_W_ZP[i];
    end
  end

  conv2d_int8_core #(
    .H(P0_H), .W(P0_W), .IC(CONV0_OUT_C), .OC(CONV1_OUT_C), .K(K), .PAD(PAD)
  ) u (
    .clk(clk), .rst_n(rst_n), .start(start),
    .in_mem(in_mem),
    .w_mem(w_mem),
    .b_mem(b_mem),
    .mult(mult_l),
    .shift(shift_l),
    .in_zp(qint8_t'(POOL0_OUT_ZP)),
    .out_zp(qint8_t'(CONV1_OUT_ZP)),
    .w_zp(w_zp_l),
    .relu_en(1'b1),
    .out_mem(out_mem),
    .done(done)
  );
endmodule

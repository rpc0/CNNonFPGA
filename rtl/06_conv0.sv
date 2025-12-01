module conv0 (
  input  logic clk,
  input  logic rst_n,
  input  logic start,
  input  types_pkg::qint8_t  in_mem  [0:model_params_pkg::IN_H*model_params_pkg::IN_W*model_params_pkg::IN_C-1],
  output types_pkg::qint8_t  out_mem [0:model_params_pkg::C0_H*model_params_pkg::C0_W*model_params_pkg::CONV0_OUT_C-1],
  output logic done
);
  import types_pkg::*;
  import model_params_pkg::*;

  localparam int WN = K*K*IN_C*CONV0_OUT_C;

  // ROMs
  qint8_t  w_mem [0:WN-1];
  qint32_t b_mem [0:CONV0_OUT_C-1];

  // Vivado-safe local arrays for params (avoid direct package-array port connection)
  qint32_t  mult_l  [0:CONV0_OUT_C-1];
  int signed shift_l[0:CONV0_OUT_C-1];
  int signed w_zp_l [0:CONV0_OUT_C-1];

  initial begin : INIT_CONV0
    // weights/bias
    $readmemh(CONV0_W_MEMH, w_mem);
    $readmemh(CONV0_B_MEMH, b_mem);

    // per-channel params (cast to exact port types)
    for (int i = 0; i < CONV0_OUT_C; i++) begin
      mult_l[i]  = qint32_t'(CONV0_MULT[i]);
      shift_l[i] = CONV0_SHIFT[i];
      w_zp_l[i]  = CONV0_W_ZP[i];
    end
  end

  conv2d_int8_core #(
    .H(IN_H), .W(IN_W), .IC(IN_C), .OC(CONV0_OUT_C), .K(K), .PAD(PAD)
  ) u (
    .clk(clk), .rst_n(rst_n), .start(start),
    .in_mem(in_mem),
    .w_mem(w_mem),
    .b_mem(b_mem),
    .mult(mult_l),
    .shift(shift_l),
    .in_zp(qint8_t'(INPUT_ZP)),
    .out_zp(qint8_t'(CONV0_OUT_ZP)),
    .w_zp(w_zp_l),
    .relu_en(1'b1),
    .out_mem(out_mem),
    .done(done)
  );
endmodule

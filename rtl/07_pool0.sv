module pool0 (
  input  logic clk,
  input  logic rst_n,
  input  logic start,
  input  types_pkg::qint8_t in_mem  [0:model_params_pkg::C0_H*model_params_pkg::C0_W*model_params_pkg::CONV0_OUT_C-1],
  output types_pkg::qint8_t out_mem [0:model_params_pkg::P0_H*model_params_pkg::P0_W*model_params_pkg::CONV0_OUT_C-1],
  output logic done
);
  import types_pkg::*;
  import model_params_pkg::*;

  maxpool2x2_int8 #(.H(C0_H), .W(C0_W), .C(CONV0_OUT_C)) u (
    .clk(clk), .rst_n(rst_n), .start(start),
    .in_mem(in_mem), .out_mem(out_mem), .done(done)
  );
endmodule

module pool1 (
  input  logic clk,
  input  logic rst_n,
  input  logic start,
  input  types_pkg::qint8_t in_mem  [0:model_params_pkg::C1_H*model_params_pkg::C1_W*model_params_pkg::CONV1_OUT_C-1],
  output types_pkg::qint8_t out_mem [0:model_params_pkg::P1_H*model_params_pkg::P1_W*model_params_pkg::CONV1_OUT_C-1],
  output logic done
);
  import types_pkg::*;
  import model_params_pkg::*;

  maxpool2x2_int8 #(.H(C1_H), .W(C1_W), .C(CONV1_OUT_C)) u (
    .clk(clk), .rst_n(rst_n), .start(start),
    .in_mem(in_mem), .out_mem(out_mem), .done(done)
  );
endmodule

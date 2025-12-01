module tb_relu;
  import types_pkg::*;
  qint8_t in_vec [0:7];
  qint8_t out_vec[0:7];
  qint8_t zp;

  relu_int8 #(.N(8)) dut(.in_vec(in_vec), .zp(zp), .out_vec(out_vec));

  initial begin
    zp = 8'sd3;
    in_vec[0]= -8'sd10; in_vec[1]=8'sd0; in_vec[2]=8'sd3; in_vec[3]=8'sd4;
    in_vec[4]= 8'sd2;  in_vec[5]=8'sd100; in_vec[6]=-8'sd1; in_vec[7]=8'sd3;

    #1;
    if (out_vec[0] !== zp) $fatal(1);
    if (out_vec[1] !== zp) $fatal(1);
    if (out_vec[2] !== zp) $fatal(1);
    if (out_vec[3] !== 8'sd4) $fatal(1);
    if (out_vec[4] !== zp) $fatal(1);
    if (out_vec[5] !== 8'sd100) $fatal(1);

    $display("[PASS] relu smoke");
    $finish;
  end
endmodule

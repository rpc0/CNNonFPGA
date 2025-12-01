module tb_dense_pred;
  import types_pkg::*;
  import model_params_pkg::*;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, start, done;
  logic [3:0] pred;
  qint8_t logits[0:DENSE_OUT-1];

  qint8_t img_in[0:IN_H*IN_W*IN_C-1];

  cnn_top dut(
    .clk(clk), .rst_n(rst_n), .start(start),
    .img_in(img_in),
    .done(done), .pred(pred), .logits(logits)
  );

  qint8_t tv_images [0:(N_TEST*IN_H*IN_W)-1];
  function automatic int img_base(int i); return i*(IN_H*IN_W); endfunction

  integer i,p,k;
  int best_k;
  int best_v;

  initial begin
    $readmemh(TV_IMAGES_MEMH, tv_images);

    rst_n = 0; start = 0;
    repeat(5) @(posedge clk);
    rst_n = 1;

    for (i=0;i<N_TEST;i=i+1) begin
      for (p=0;p<IN_H*IN_W;p=p+1)
        img_in[p] = tv_images[img_base(i)+p];

      @(posedge clk); start <= 1;
      @(posedge clk); start <= 0;

      wait(done);
      @(posedge clk);

      best_k = 0;
      best_v = -999999;
      for (k=0;k<DENSE_OUT;k=k+1) begin
        if ($signed(logits[k]) > best_v) begin
          best_v = $signed(logits[k]);
          best_k = k;
        end
      end

      if (pred !== best_k[3:0]) begin
        $display("[FAIL] i=%0d pred=%0d argmax=%0d", i, pred, best_k);
        $fatal(1, "pred != argmax(logits)");
      end
    end

    $display("[PASS] tb_dense_pred");
    $finish;
  end
endmodule

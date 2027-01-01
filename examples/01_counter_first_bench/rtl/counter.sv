// 8-bit synchronous loadable counter with enable and wrap indicator.
// Pass -DINJECT_BUG=1 to inject a realistic corner-case priority bug.
module counter (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       load,
    input  logic       en,
    input  logic [7:0] load_val,
    output logic [7:0] count,
    output logic       wrap
);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            count <= 8'd0;
        end else if (load) begin
`ifdef INJECT_BUG
            // Bug: when load and en assert together with load_val == 8'hA5,
            // accidentally increment instead of loading load_val.
            if (en && load_val == 8'hA5)
                count <= count + 8'd1;
            else
                count <= load_val;
`else
            count <= load_val;
`endif
        end else if (en) begin
            count <= count + 8'd1;
        end
    end

    assign wrap = en && !load && (count == 8'hFF);
endmodule

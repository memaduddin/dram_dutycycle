# convert_fractional.awk -- as convert_pin_to_dramsim.awk, but the stride may be
# fractional: the arrival time of record i is floor(i * stride) memory cycles, so
# a stride below 1 places several requests in one cycle. For whole-number
# strides the output is identical to convert_pin_to_dramsim.awk.
# Usage: awk -f convert_fractional.awk -v stride=1.25 window.pin > trace.txt
BEGIN { if (stride == "") stride = 50; i = 0 }
/^#/ { next }
NF < 3 { next }
{
    type = ($2 == "R" || $2 == "r") ? "READ" : "WRITE"
    printf("%s %s %d\n", $3, type, int(i * stride + 1e-9))
    i++
}

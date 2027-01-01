; Bare-metal freestanding LLVM IR fixture (zero-alloc)
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Descending-alignment 16-byte stack tri-state value (zero heap allocation)
%BmTriVal = type { double, i32, i8, [3 x i8] }
; Non-owning read-only fixed-array view (outer Result tag/err + length + elems ptr)
%BmArrView = type { i8, i32, i32, ptr }

@.str.empty = private unnamed_addr constant [1 x i8] c"\00", align 1
@.str.dk.1 = private unnamed_addr constant [11 x i8] c"number.add\00", align 1
@.str.cd.1 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.2 = private unnamed_addr constant [11 x i8] c"number.add\00", align 1
@.str.cd.2 = private unnamed_addr constant [18 x i8] c"non-finite-result\00", align 1
@.str.dk.3 = private unnamed_addr constant [16 x i8] c"number.multiply\00", align 1
@.str.cd.3 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.4 = private unnamed_addr constant [16 x i8] c"number.multiply\00", align 1
@.str.cd.4 = private unnamed_addr constant [18 x i8] c"non-finite-result\00", align 1
@.str.dk.5 = private unnamed_addr constant [14 x i8] c"number.divide\00", align 1
@.str.cd.5 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.6 = private unnamed_addr constant [14 x i8] c"number.divide\00", align 1
@.str.cd.6 = private unnamed_addr constant [17 x i8] c"division-by-zero\00", align 1
@.str.dk.7 = private unnamed_addr constant [14 x i8] c"number.divide\00", align 1
@.str.cd.7 = private unnamed_addr constant [18 x i8] c"non-finite-result\00", align 1
@.str.dk.8 = private unnamed_addr constant [16 x i8] c"number.lessThan\00", align 1
@.str.cd.8 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.9 = private unnamed_addr constant [13 x i8] c"number.floor\00", align 1
@.str.cd.9 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.10 = private unnamed_addr constant [12 x i8] c"value.equal\00", align 1
@.str.cd.10 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.11 = private unnamed_addr constant [13 x i8] c"value.select\00", align 1
@.str.cd.11 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.12 = private unnamed_addr constant [11 x i8] c"event.emit\00", align 1
@.str.cd.12 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.13 = private unnamed_addr constant [8 x i8] c"map.get\00", align 1
@.str.cd.13 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.14 = private unnamed_addr constant [8 x i8] c"map.get\00", align 1
@.str.cd.14 = private unnamed_addr constant [12 x i8] c"missing-key\00", align 1
@.str.dk.15 = private unnamed_addr constant [8 x i8] c"bit.and\00", align 1
@.str.cd.15 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.16 = private unnamed_addr constant [7 x i8] c"bit.or\00", align 1
@.str.cd.16 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.17 = private unnamed_addr constant [8 x i8] c"bit.xor\00", align 1
@.str.cd.17 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.18 = private unnamed_addr constant [8 x i8] c"bit.shl\00", align 1
@.str.cd.18 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.19 = private unnamed_addr constant [8 x i8] c"bit.shr\00", align 1
@.str.cd.19 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.20 = private unnamed_addr constant [13 x i8] c"array.length\00", align 1
@.str.cd.20 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.21 = private unnamed_addr constant [10 x i8] c"array.get\00", align 1
@.str.cd.21 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.22 = private unnamed_addr constant [10 x i8] c"array.get\00", align 1
@.str.cd.22 = private unnamed_addr constant [19 x i8] c"index-out-of-range\00", align 1
@.str.dk.23 = private unnamed_addr constant [10 x i8] c"array.set\00", align 1
@.str.cd.23 = private unnamed_addr constant [17 x i8] c"invalid-argument\00", align 1
@.str.dk.24 = private unnamed_addr constant [10 x i8] c"array.set\00", align 1
@.str.cd.24 = private unnamed_addr constant [19 x i8] c"index-out-of-range\00", align 1

define ptr @proto_fsm_error_def_key(i32 %err_id) nounwind nofree nosync willreturn {
entry:
  switch i32 %err_id, label %unknown [
    i32 1, label %e_1
    i32 2, label %e_2
    i32 3, label %e_3
    i32 4, label %e_4
    i32 5, label %e_5
    i32 6, label %e_6
    i32 7, label %e_7
    i32 8, label %e_8
    i32 9, label %e_9
    i32 10, label %e_10
    i32 11, label %e_11
    i32 12, label %e_12
    i32 13, label %e_13
    i32 14, label %e_14
    i32 15, label %e_15
    i32 16, label %e_16
    i32 17, label %e_17
    i32 18, label %e_18
    i32 19, label %e_19
    i32 20, label %e_20
    i32 21, label %e_21
    i32 22, label %e_22
    i32 23, label %e_23
    i32 24, label %e_24
  ]
e_1:
  ret ptr @.str.dk.1
e_2:
  ret ptr @.str.dk.2
e_3:
  ret ptr @.str.dk.3
e_4:
  ret ptr @.str.dk.4
e_5:
  ret ptr @.str.dk.5
e_6:
  ret ptr @.str.dk.6
e_7:
  ret ptr @.str.dk.7
e_8:
  ret ptr @.str.dk.8
e_9:
  ret ptr @.str.dk.9
e_10:
  ret ptr @.str.dk.10
e_11:
  ret ptr @.str.dk.11
e_12:
  ret ptr @.str.dk.12
e_13:
  ret ptr @.str.dk.13
e_14:
  ret ptr @.str.dk.14
e_15:
  ret ptr @.str.dk.15
e_16:
  ret ptr @.str.dk.16
e_17:
  ret ptr @.str.dk.17
e_18:
  ret ptr @.str.dk.18
e_19:
  ret ptr @.str.dk.19
e_20:
  ret ptr @.str.dk.20
e_21:
  ret ptr @.str.dk.21
e_22:
  ret ptr @.str.dk.22
e_23:
  ret ptr @.str.dk.23
e_24:
  ret ptr @.str.dk.24
unknown:
  ret ptr @.str.empty
}

define ptr @proto_fsm_error_code(i32 %err_id) nounwind nofree nosync willreturn {
entry:
  switch i32 %err_id, label %unknown [
    i32 1, label %e_1
    i32 2, label %e_2
    i32 3, label %e_3
    i32 4, label %e_4
    i32 5, label %e_5
    i32 6, label %e_6
    i32 7, label %e_7
    i32 8, label %e_8
    i32 9, label %e_9
    i32 10, label %e_10
    i32 11, label %e_11
    i32 12, label %e_12
    i32 13, label %e_13
    i32 14, label %e_14
    i32 15, label %e_15
    i32 16, label %e_16
    i32 17, label %e_17
    i32 18, label %e_18
    i32 19, label %e_19
    i32 20, label %e_20
    i32 21, label %e_21
    i32 22, label %e_22
    i32 23, label %e_23
    i32 24, label %e_24
  ]
e_1:
  ret ptr @.str.cd.1
e_2:
  ret ptr @.str.cd.2
e_3:
  ret ptr @.str.cd.3
e_4:
  ret ptr @.str.cd.4
e_5:
  ret ptr @.str.cd.5
e_6:
  ret ptr @.str.cd.6
e_7:
  ret ptr @.str.cd.7
e_8:
  ret ptr @.str.cd.8
e_9:
  ret ptr @.str.cd.9
e_10:
  ret ptr @.str.cd.10
e_11:
  ret ptr @.str.cd.11
e_12:
  ret ptr @.str.cd.12
e_13:
  ret ptr @.str.cd.13
e_14:
  ret ptr @.str.cd.14
e_15:
  ret ptr @.str.cd.15
e_16:
  ret ptr @.str.cd.16
e_17:
  ret ptr @.str.cd.17
e_18:
  ret ptr @.str.cd.18
e_19:
  ret ptr @.str.cd.19
e_20:
  ret ptr @.str.cd.20
e_21:
  ret ptr @.str.cd.21
e_22:
  ret ptr @.str.cd.22
e_23:
  ret ptr @.str.cd.23
e_24:
  ret ptr @.str.cd.24
unknown:
  ret ptr @.str.empty
}

define internal %BmTriVal @__bm_mk_absent() nounwind nofree nosync willreturn "no-builtins" {
entry:
  %v0 = insertvalue %BmTriVal zeroinitializer, i8 0, 2
  ret %BmTriVal %v0
}

define internal %BmTriVal @__bm_mk_null() nounwind nofree nosync willreturn "no-builtins" {
entry:
  %v0 = insertvalue %BmTriVal zeroinitializer, i8 1, 2
  ret %BmTriVal %v0
}

define internal %BmTriVal @__bm_mk_bool(i1 %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %u = zext i1 %b to i32
  %v0 = insertvalue %BmTriVal zeroinitializer, i32 %u, 1
  %v1 = insertvalue %BmTriVal %v0, i8 2, 2
  ret %BmTriVal %v1
}

define internal %BmTriVal @__bm_mk_num(double %x) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %v0 = insertvalue %BmTriVal zeroinitializer, double %x, 0
  %v1 = insertvalue %BmTriVal %v0, i8 3, 2
  ret %BmTriVal %v1
}

define internal %BmTriVal @__bm_mk_err(i32 %err_id) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %v0 = insertvalue %BmTriVal zeroinitializer, i32 %err_id, 1
  %v1 = insertvalue %BmTriVal %v0, i8 4, 2
  ret %BmTriVal %v1
}

; Pure IEEE-754 finiteness check (zero libm dependency)
define internal i1 @__bm_f64_is_finite(double %x) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %bits = bitcast double %x to i64
  %exp = and i64 %bits, 9218868437227405312
  %fin = icmp ne i64 %exp, 9218868437227405312
  ret i1 %fin
}

; Normalize -0.0 -> +0.0 (only for arithmetic ops and event.emit numeric channel)
define internal double @__bm_f64_norm_zero(double %x) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %is_z = fcmp oeq double %x, 0x0000000000000000
  %res = select i1 %is_z, double 0x0000000000000000, double %x
  ret double %res
}

; Pure IEEE-754 trunc & floor (zero libm dependency)
define internal double @__bm_f64_trunc(double %x) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %bits = bitcast double %x to i64
  %shr = lshr i64 %bits, 52
  %exp_raw = and i64 %shr, 2047
  %exp = sub i64 %exp_raw, 1023
  %neg_exp = icmp slt i64 %exp, 0
  br i1 %neg_exp, label %ret_sz, label %chk_big
ret_sz:
  %sbit = and i64 %bits, -9223372036854775808
  %sz = bitcast i64 %sbit to double
  ret double %sz
chk_big:
  %ge52 = icmp sge i64 %exp, 52
  br i1 %ge52, label %ret_x, label %mask
ret_x:
  ret double %x
mask:
  %shift = sub i64 52, %exp
  %one_shl = shl i64 1, %shift
  %fmask = sub i64 %one_shl, 1
  %imask = xor i64 %fmask, -1
  %tbits = and i64 %bits, %imask
  %tval = bitcast i64 %tbits to double
  ret double %tval
}

define internal double @__bm_f64_floor(double %x) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %t = call double @__bm_f64_trunc(double %x)
  %lt = fcmp olt double %x, %t
  %tm1 = fsub double %t, 0x3FF0000000000000
  %res = select i1 %lt, double %tm1, double %t
  ret double %res
}

define internal i1 @__bm_f64_is_u32(double %x) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %fin = call i1 @__bm_f64_is_finite(double %x)
  br i1 %fin, label %chk_rng, label %ret_false
chk_rng:
  %ge0 = fcmp oge double %x, 0x0000000000000000
  %le_max = fcmp ole double %x, 0x41EFFFFFFFE00000
  %in_rng = and i1 %ge0, %le_max
  br i1 %in_rng, label %chk_int, label %ret_false
chk_int:
  %t = call double @__bm_f64_trunc(double %x)
  %is_int = fcmp oeq double %t, %x
  ret i1 %is_int
ret_false:
  ret i1 false
}

define internal i1 @__bm_f64_is_shift(double %x) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %fin = call i1 @__bm_f64_is_finite(double %x)
  br i1 %fin, label %chk_rng, label %ret_false
chk_rng:
  %ge0 = fcmp oge double %x, 0x0000000000000000
  %le_max = fcmp ole double %x, 0x403F000000000000
  %in_rng = and i1 %ge0, %le_max
  br i1 %in_rng, label %chk_int, label %ret_false
chk_int:
  %t = call double @__bm_f64_trunc(double %x)
  %is_int = fcmp oeq double %t, %x
  ret i1 %is_int
ret_false:
  ret i1 false
}

; --- P0 Primitive Helpers (strict left-first Error -> Absent -> Domain -> Op) ---

define internal %BmTriVal @__bm_prim_add(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_fin, label %ret_inv
chk_fin:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %fa = call i1 @__bm_f64_is_finite(double %va)
  %fb = call i1 @__bm_f64_is_finite(double %vb)
  %both_fin = and i1 %fa, %fb
  br i1 %both_fin, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 1)
  ret %BmTriVal %ie
do_op:
  %sum = fadd double %va, %vb
  %rfin = call i1 @__bm_f64_is_finite(double %sum)
  br i1 %rfin, label %ok, label %overflow
ok:
  %norm = call double @__bm_f64_norm_zero(double %sum)
  %res = call %BmTriVal @__bm_mk_num(double %norm)
  ret %BmTriVal %res
overflow:
  %oe = call %BmTriVal @__bm_mk_err(i32 2)
  ret %BmTriVal %oe
}

define internal %BmTriVal @__bm_prim_mul(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_fin, label %ret_inv
chk_fin:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %fa = call i1 @__bm_f64_is_finite(double %va)
  %fb = call i1 @__bm_f64_is_finite(double %vb)
  %both_fin = and i1 %fa, %fb
  br i1 %both_fin, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 3)
  ret %BmTriVal %ie
do_op:
  %prod = fmul double %va, %vb
  %rfin = call i1 @__bm_f64_is_finite(double %prod)
  br i1 %rfin, label %ok, label %overflow
ok:
  %norm = call double @__bm_f64_norm_zero(double %prod)
  %res = call %BmTriVal @__bm_mk_num(double %norm)
  ret %BmTriVal %res
overflow:
  %oe = call %BmTriVal @__bm_mk_err(i32 4)
  ret %BmTriVal %oe
}

define internal %BmTriVal @__bm_prim_div(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_fin, label %ret_inv
chk_fin:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %fa = call i1 @__bm_f64_is_finite(double %va)
  %fb = call i1 @__bm_f64_is_finite(double %vb)
  %both_fin = and i1 %fa, %fb
  br i1 %both_fin, label %chk_zero, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 5)
  ret %BmTriVal %ie
chk_zero:
  %bz = fcmp oeq double %vb, 0x0000000000000000
  br i1 %bz, label %ret_dz, label %do_op
ret_dz:
  %dz = call %BmTriVal @__bm_mk_err(i32 6)
  ret %BmTriVal %dz
do_op:
  %q = fdiv double %va, %vb
  %rfin = call i1 @__bm_f64_is_finite(double %q)
  br i1 %rfin, label %ok, label %overflow
ok:
  %norm = call double @__bm_f64_norm_zero(double %q)
  %res = call %BmTriVal @__bm_mk_num(double %norm)
  ret %BmTriVal %res
overflow:
  %oe = call %BmTriVal @__bm_mk_err(i32 7)
  ret %BmTriVal %oe
}

define internal %BmTriVal @__bm_prim_lt(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_fin, label %ret_inv
chk_fin:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %fa = call i1 @__bm_f64_is_finite(double %va)
  %fb = call i1 @__bm_f64_is_finite(double %vb)
  %both_fin = and i1 %fa, %fb
  br i1 %both_fin, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 8)
  ret %BmTriVal %ie
do_op:
  %cmp = fcmp olt double %va, %vb
  %res = call %BmTriVal @__bm_mk_bool(i1 %cmp)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_floor(%BmTriVal %a) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_abs
ret_a:
  ret %BmTriVal %a
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  br i1 %a_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  br i1 %a_num, label %chk_fin, label %ret_inv
chk_fin:
  %va = extractvalue %BmTriVal %a, 0
  %fa = call i1 @__bm_f64_is_finite(double %va)
  br i1 %fa, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 9)
  ret %BmTriVal %ie
do_op:
  %fl = call double @__bm_f64_floor(double %va)
  %norm = call double @__bm_f64_norm_zero(double %fl)
  %res = call %BmTriVal @__bm_mk_num(double %norm)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_bit_and(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_rng, label %ret_inv
chk_rng:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %ok_a = call i1 @__bm_f64_is_u32(double %va)
  %ok_b = call i1 @__bm_f64_is_u32(double %vb)
  %both_ok = and i1 %ok_a, %ok_b
  br i1 %both_ok, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 15)
  ret %BmTriVal %ie
do_op:
  %va0 = call double @__bm_f64_norm_zero(double %va)
  %vb0 = call double @__bm_f64_norm_zero(double %vb)
  %ua = fptoui double %va0 to i32
  %ub = fptoui double %vb0 to i32
  %ur = and i32 %ua, %ub
  %fr = uitofp i32 %ur to double
  %res = call %BmTriVal @__bm_mk_num(double %fr)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_bit_or(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_rng, label %ret_inv
chk_rng:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %ok_a = call i1 @__bm_f64_is_u32(double %va)
  %ok_b = call i1 @__bm_f64_is_u32(double %vb)
  %both_ok = and i1 %ok_a, %ok_b
  br i1 %both_ok, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 16)
  ret %BmTriVal %ie
do_op:
  %va0 = call double @__bm_f64_norm_zero(double %va)
  %vb0 = call double @__bm_f64_norm_zero(double %vb)
  %ua = fptoui double %va0 to i32
  %ub = fptoui double %vb0 to i32
  %ur = or i32 %ua, %ub
  %fr = uitofp i32 %ur to double
  %res = call %BmTriVal @__bm_mk_num(double %fr)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_bit_xor(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_rng, label %ret_inv
chk_rng:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %ok_a = call i1 @__bm_f64_is_u32(double %va)
  %ok_b = call i1 @__bm_f64_is_u32(double %vb)
  %both_ok = and i1 %ok_a, %ok_b
  br i1 %both_ok, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 17)
  ret %BmTriVal %ie
do_op:
  %va0 = call double @__bm_f64_norm_zero(double %va)
  %vb0 = call double @__bm_f64_norm_zero(double %vb)
  %ua = fptoui double %va0 to i32
  %ub = fptoui double %vb0 to i32
  %ur = xor i32 %ua, %ub
  %fr = uitofp i32 %ur to double
  %res = call %BmTriVal @__bm_mk_num(double %fr)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_bit_shl(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_rng, label %ret_inv
chk_rng:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %ok_a = call i1 @__bm_f64_is_u32(double %va)
  %ok_b = call i1 @__bm_f64_is_shift(double %vb)
  %both_ok = and i1 %ok_a, %ok_b
  br i1 %both_ok, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 18)
  ret %BmTriVal %ie
do_op:
  %va0 = call double @__bm_f64_norm_zero(double %va)
  %vb0 = call double @__bm_f64_norm_zero(double %vb)
  %ua = fptoui double %va0 to i32
  %ub = fptoui double %vb0 to i32
  %ur = shl i32 %ua, %ub
  %fr = uitofp i32 %ur to double
  %res = call %BmTriVal @__bm_mk_num(double %fr)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_bit_shr(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom:
  %a_num = icmp eq i8 %ta, 3
  %b_num = icmp eq i8 %tb, 3
  %both_num = and i1 %a_num, %b_num
  br i1 %both_num, label %chk_rng, label %ret_inv
chk_rng:
  %va = extractvalue %BmTriVal %a, 0
  %vb = extractvalue %BmTriVal %b, 0
  %ok_a = call i1 @__bm_f64_is_u32(double %va)
  %ok_b = call i1 @__bm_f64_is_shift(double %vb)
  %both_ok = and i1 %ok_a, %ok_b
  br i1 %both_ok, label %do_op, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 19)
  ret %BmTriVal %ie
do_op:
  %va0 = call double @__bm_f64_norm_zero(double %va)
  %vb0 = call double @__bm_f64_norm_zero(double %vb)
  %ua = fptoui double %va0 to i32
  %ub = fptoui double %vb0 to i32
  %ur = lshr i32 %ua, %ub
  %fr = uitofp i32 %ur to double
  %res = call %BmTriVal @__bm_mk_num(double %fr)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_eq(%BmTriVal %a, %BmTriVal %b) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %a_err = icmp eq i8 %ta, 4
  br i1 %a_err, label %ret_a, label %chk_b_err
ret_a:
  ret %BmTriVal %a
chk_b_err:
  %tb = extractvalue %BmTriVal %b, 2
  %b_err = icmp eq i8 %tb, 4
  br i1 %b_err, label %ret_b, label %chk_abs
ret_b:
  ret %BmTriVal %b
chk_abs:
  %a_abs = icmp eq i8 %ta, 0
  %b_abs = icmp eq i8 %tb, 0
  %any_abs = or i1 %a_abs, %b_abs
  br i1 %any_abs, label %ret_abs, label %chk_dom_a
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_dom_a:
  %a_is_num = icmp eq i8 %ta, 3
  br i1 %a_is_num, label %chk_fin_a, label %chk_dom_b
chk_fin_a:
  %va_d = extractvalue %BmTriVal %a, 0
  %fa = call i1 @__bm_f64_is_finite(double %va_d)
  br i1 %fa, label %chk_dom_b, label %ret_inv
chk_dom_b:
  %b_is_num = icmp eq i8 %tb, 3
  br i1 %b_is_num, label %chk_fin_b, label %do_cmp
chk_fin_b:
  %vb_d = extractvalue %BmTriVal %b, 0
  %fb = call i1 @__bm_f64_is_finite(double %vb_d)
  br i1 %fb, label %do_cmp, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 10)
  ret %BmTriVal %ie
do_cmp:
  %same_tag = icmp eq i8 %ta, %tb
  br i1 %same_tag, label %cmp_same, label %ret_false
cmp_same:
  %is_null = icmp eq i8 %ta, 1
  br i1 %is_null, label %ret_true, label %chk_bool
chk_bool:
  %is_bool = icmp eq i8 %ta, 2
  br i1 %is_bool, label %cmp_bool, label %cmp_num
cmp_bool:
  %ba = extractvalue %BmTriVal %a, 1
  %bb = extractvalue %BmTriVal %b, 1
  %beq = icmp eq i32 %ba, %bb
  %bres = call %BmTriVal @__bm_mk_bool(i1 %beq)
  ret %BmTriVal %bres
cmp_num:
  %na = extractvalue %BmTriVal %a, 0
  %nb = extractvalue %BmTriVal %b, 0
  %neq = fcmp oeq double %na, %nb
  %nres = call %BmTriVal @__bm_mk_bool(i1 %neq)
  ret %BmTriVal %nres
ret_true:
  %tr = call %BmTriVal @__bm_mk_bool(i1 true)
  ret %BmTriVal %tr
ret_false:
  %fr = call %BmTriVal @__bm_mk_bool(i1 false)
  ret %BmTriVal %fr
}

define internal %BmTriVal @__bm_prim_select(%BmTriVal %cond, %BmTriVal %wt, %BmTriVal %wf) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %tc = extractvalue %BmTriVal %cond, 2
  %c_err = icmp eq i8 %tc, 4
  br i1 %c_err, label %ret_c, label %chk_abs
ret_c:
  ret %BmTriVal %cond
chk_abs:
  %c_abs = icmp eq i8 %tc, 0
  br i1 %c_abs, label %ret_c, label %chk_bool
chk_bool:
  %c_bool = icmp eq i8 %tc, 2
  br i1 %c_bool, label %do_sel, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 11)
  ret %BmTriVal %ie
do_sel:
  %cv = extractvalue %BmTriVal %cond, 1
  %is_t = icmp ne i32 %cv, 0
  %res = select i1 %is_t, %BmTriVal %wt, %BmTriVal %wf
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_is_absent(%BmTriVal %a) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %is_abs = icmp eq i8 %ta, 0
  %res = call %BmTriVal @__bm_mk_bool(i1 %is_abs)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_is_error(%BmTriVal %a) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %ta = extractvalue %BmTriVal %a, 2
  %is_err = icmp eq i8 %ta, 4
  %res = call %BmTriVal @__bm_mk_bool(i1 %is_err)
  ret %BmTriVal %res
}

; Validate event.emit channel (Absent or Null or finite Number -> OK; Error -> propagate; else invalid-argument)
define internal %BmTriVal @__bm_check_emit_channel(%BmTriVal %ch) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %tc = extractvalue %BmTriVal %ch, 2
  %c_err = icmp eq i8 %tc, 4
  br i1 %c_err, label %ret_ch, label %chk_ok_tag
ret_ch:
  ret %BmTriVal %ch
chk_ok_tag:
  %is_abs = icmp eq i8 %tc, 0
  %is_null = icmp eq i8 %tc, 1
  %ok_simple = or i1 %is_abs, %is_null
  br i1 %ok_simple, label %ret_ok, label %chk_num
chk_num:
  %is_num = icmp eq i8 %tc, 3
  br i1 %is_num, label %chk_fin, label %ret_inv
chk_fin:
  %vn = extractvalue %BmTriVal %ch, 0
  %fin = call i1 @__bm_f64_is_finite(double %vn)
  br i1 %fin, label %ret_ok, label %ret_inv
ret_ok:
  %okv = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %okv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 12)
  ret %BmTriVal %ie
}

; --- FA-2 Fixed-Array Helpers (zero heap, zero libc, no-builtins) ---

define internal %BmArrView @__bm_mk_arr_view(i8 %tag, i32 %err_id, i32 %len, ptr %elems) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %v0 = insertvalue %BmArrView zeroinitializer, i8 %tag, 0
  %v1 = insertvalue %BmArrView %v0, i32 %err_id, 1
  %v2 = insertvalue %BmArrView %v1, i32 %len, 2
  %v3 = insertvalue %BmArrView %v2, ptr %elems, 3
  ret %BmArrView %v3
}

define internal i1 @__bm_f64_is_safe_nonneg_int(double %x) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %fin = call i1 @__bm_f64_is_finite(double %x)
  br i1 %fin, label %chk_rng, label %ret_false
chk_rng:
  %ge0 = fcmp oge double %x, 0x0000000000000000
  %le_max = fcmp ole double %x, 0x433FFFFFFFFFFFFF
  %in_rng = and i1 %ge0, %le_max
  br i1 %in_rng, label %chk_int, label %ret_false
chk_int:
  %t = call double @__bm_f64_trunc(double %x)
  %is_int = fcmp oeq double %t, %x
  ret i1 %is_int
ret_false:
  ret i1 false
}

define internal i1 @__bm_arr_slots_valid(ptr %elems, i32 %len) nounwind nofree nosync willreturn "no-builtins" {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %ok ]
  %done = icmp uge i32 %i, %len
  br i1 %done, label %ret_true, label %body
body:
  %p = getelementptr inbounds %BmTriVal, ptr %elems, i32 %i
  %v = load %BmTriVal, ptr %p
  %t = extractvalue %BmTriVal %v, 2
  %is_null = icmp eq i8 %t, 1
  %is_bool = icmp eq i8 %t, 2
  %is_nb = or i1 %is_null, %is_bool
  br i1 %is_nb, label %ok, label %chk_num
chk_num:
  %is_num = icmp eq i8 %t, 3
  br i1 %is_num, label %chk_fin, label %ret_false
chk_fin:
  %num = extractvalue %BmTriVal %v, 0
  %fin = call i1 @__bm_f64_is_finite(double %num)
  br i1 %fin, label %ok, label %ret_false
ok:
  %next = add i32 %i, 1
  br label %loop
ret_true:
  ret i1 true
ret_false:
  ret i1 false
}

define internal void @__bm_arr_copy(ptr %dst, ptr %src, i32 %len) nounwind nofree nosync willreturn "no-builtins" {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %done = icmp uge i32 %i, %len
  br i1 %done, label %exit, label %body
body:
  %sp = getelementptr inbounds %BmTriVal, ptr %src, i32 %i
  %dp = getelementptr inbounds %BmTriVal, ptr %dst, i32 %i
  %val = load %BmTriVal, ptr %sp
  %s0 = extractvalue %BmTriVal %val, 0
  %s1 = extractvalue %BmTriVal %val, 1
  %s2 = extractvalue %BmTriVal %val, 2
  %d0 = getelementptr inbounds %BmTriVal, ptr %dp, i32 0, i32 0
  %d1 = getelementptr inbounds %BmTriVal, ptr %dp, i32 0, i32 1
  %d2 = getelementptr inbounds %BmTriVal, ptr %dp, i32 0, i32 2
  store double %s0, ptr %d0
  store i32 %s1, ptr %d1
  store i8 %s2, ptr %d2
  %next = add i32 %i, 1
  br label %loop
exit:
  ret void
}

define internal %BmTriVal @__bm_prim_array_length(%BmArrView %arr, i1 %skip_d7) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %tag = extractvalue %BmArrView %arr, 0
  %is_err = icmp eq i8 %tag, 4
  br i1 %is_err, label %ret_err, label %chk_abs
ret_err:
  %eid = extractvalue %BmArrView %arr, 1
  %ev = call %BmTriVal @__bm_mk_err(i32 %eid)
  ret %BmTriVal %ev
chk_abs:
  %is_abs = icmp eq i8 %tag, 0
  br i1 %is_abs, label %ret_abs, label %chk_d7
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_d7:
  %len = extractvalue %BmArrView %arr, 2
  br i1 %skip_d7, label %ret_len, label %do_d7
do_d7:
  %elems = extractvalue %BmArrView %arr, 3
  %valid = call i1 @__bm_arr_slots_valid(ptr %elems, i32 %len)
  br i1 %valid, label %ret_len, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 20)
  ret %BmTriVal %ie
ret_len:
  %flen = uitofp i32 %len to double
  %res = call %BmTriVal @__bm_mk_num(double %flen)
  ret %BmTriVal %res
}

define internal %BmTriVal @__bm_prim_array_get(%BmArrView %arr, %BmTriVal %idx, i1 %skip_d7) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %atag = extractvalue %BmArrView %arr, 0
  %a_err = icmp eq i8 %atag, 4
  br i1 %a_err, label %ret_a_err, label %chk_i_err
ret_a_err:
  %aeid = extractvalue %BmArrView %arr, 1
  %aev = call %BmTriVal @__bm_mk_err(i32 %aeid)
  ret %BmTriVal %aev
chk_i_err:
  %itag = extractvalue %BmTriVal %idx, 2
  %i_err = icmp eq i8 %itag, 4
  br i1 %i_err, label %ret_i_err, label %chk_abs
ret_i_err:
  ret %BmTriVal %idx
chk_abs:
  %a_abs = icmp eq i8 %atag, 0
  %i_abs = icmp eq i8 %itag, 0
  %any_abs = or i1 %a_abs, %i_abs
  br i1 %any_abs, label %ret_abs, label %chk_slots
ret_abs:
  %av = call %BmTriVal @__bm_mk_absent()
  ret %BmTriVal %av
chk_slots:
  %len = extractvalue %BmArrView %arr, 2
  %elems = extractvalue %BmArrView %arr, 3
  br i1 %skip_d7, label %chk_idx_tag, label %do_d7
do_d7:
  %valid = call i1 @__bm_arr_slots_valid(ptr %elems, i32 %len)
  br i1 %valid, label %chk_idx_tag, label %ret_inv
chk_idx_tag:
  %i_num_tag = icmp eq i8 %itag, 3
  br i1 %i_num_tag, label %chk_idx_dom, label %ret_inv
chk_idx_dom:
  %inum = extractvalue %BmTriVal %idx, 0
  %idx_ok = call i1 @__bm_f64_is_safe_nonneg_int(double %inum)
  br i1 %idx_ok, label %chk_oob, label %ret_inv
ret_inv:
  %ie = call %BmTriVal @__bm_mk_err(i32 21)
  ret %BmTriVal %ie
chk_oob:
  %flen = uitofp i32 %len to double
  %oob = fcmp oge double %inum, %flen
  br i1 %oob, label %ret_oob, label %do_get
ret_oob:
  %oe = call %BmTriVal @__bm_mk_err(i32 22)
  ret %BmTriVal %oe
do_get:
  %inorm = call double @__bm_f64_norm_zero(double %inum)
  %ui = fptoui double %inorm to i32
  %ep = getelementptr inbounds %BmTriVal, ptr %elems, i32 %ui
  %res = load %BmTriVal, ptr %ep
  ret %BmTriVal %res
}

define internal %BmArrView @__bm_prim_array_set(%BmArrView %arr, %BmTriVal %idx, %BmTriVal %val, ptr %out_elems, i1 %skip_d7) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %atag = extractvalue %BmArrView %arr, 0
  %len = extractvalue %BmArrView %arr, 2
  %elems = extractvalue %BmArrView %arr, 3
  %a_err = icmp eq i8 %atag, 4
  br i1 %a_err, label %ret_a_err, label %chk_i_err
ret_a_err:
  %aeid = extractvalue %BmArrView %arr, 1
  %aev = call %BmArrView @__bm_mk_arr_view(i8 4, i32 %aeid, i32 %len, ptr null)
  ret %BmArrView %aev
chk_i_err:
  %itag = extractvalue %BmTriVal %idx, 2
  %i_err = icmp eq i8 %itag, 4
  br i1 %i_err, label %ret_i_err, label %chk_v_err
ret_i_err:
  %ieid = extractvalue %BmTriVal %idx, 1
  %iev = call %BmArrView @__bm_mk_arr_view(i8 4, i32 %ieid, i32 %len, ptr null)
  ret %BmArrView %iev
chk_v_err:
  %vtag = extractvalue %BmTriVal %val, 2
  %v_err = icmp eq i8 %vtag, 4
  br i1 %v_err, label %ret_v_err, label %chk_abs
ret_v_err:
  %veid = extractvalue %BmTriVal %val, 1
  %vev = call %BmArrView @__bm_mk_arr_view(i8 4, i32 %veid, i32 %len, ptr null)
  ret %BmArrView %vev
chk_abs:
  %a_abs = icmp eq i8 %atag, 0
  %i_abs = icmp eq i8 %itag, 0
  %v_abs = icmp eq i8 %vtag, 0
  %ai_abs = or i1 %a_abs, %i_abs
  %any_abs = or i1 %ai_abs, %v_abs
  br i1 %any_abs, label %ret_abs, label %chk_slots
ret_abs:
  %av = call %BmArrView @__bm_mk_arr_view(i8 0, i32 0, i32 %len, ptr null)
  ret %BmArrView %av
chk_slots:
  br i1 %skip_d7, label %chk_idx_tag, label %do_d7
do_d7:
  %valid = call i1 @__bm_arr_slots_valid(ptr %elems, i32 %len)
  br i1 %valid, label %chk_idx_tag, label %ret_inv
chk_idx_tag:
  %i_num_tag = icmp eq i8 %itag, 3
  br i1 %i_num_tag, label %chk_idx_dom, label %ret_inv
chk_idx_dom:
  %inum = extractvalue %BmTriVal %idx, 0
  %idx_ok = call i1 @__bm_f64_is_safe_nonneg_int(double %inum)
  br i1 %idx_ok, label %chk_val_tag, label %ret_inv
chk_val_tag:
  %v_null = icmp eq i8 %vtag, 1
  %v_bool = icmp eq i8 %vtag, 2
  %v_nb = or i1 %v_null, %v_bool
  br i1 %v_nb, label %chk_oob, label %chk_val_num
chk_val_num:
  %v_num_tag = icmp eq i8 %vtag, 3
  br i1 %v_num_tag, label %chk_val_fin, label %ret_inv
chk_val_fin:
  %vnum = extractvalue %BmTriVal %val, 0
  %vfin = call i1 @__bm_f64_is_finite(double %vnum)
  br i1 %vfin, label %chk_oob, label %ret_inv
ret_inv:
  %ie = call %BmArrView @__bm_mk_arr_view(i8 4, i32 23, i32 %len, ptr null)
  ret %BmArrView %ie
chk_oob:
  %flen = uitofp i32 %len to double
  %oob = fcmp oge double %inum, %flen
  br i1 %oob, label %ret_oob, label %do_set
ret_oob:
  %oe = call %BmArrView @__bm_mk_arr_view(i8 4, i32 24, i32 %len, ptr null)
  ret %BmArrView %oe
do_set:
  %same = icmp eq ptr %out_elems, %elems
  br i1 %same, label %do_write, label %do_copy
do_copy:
  call void @__bm_arr_copy(ptr %out_elems, ptr %elems, i32 %len)
  br label %do_write
do_write:
  %inorm = call double @__bm_f64_norm_zero(double %inum)
  %ui = fptoui double %inorm to i32
  %dp = getelementptr inbounds %BmTriVal, ptr %out_elems, i32 %ui
  %vs0 = extractvalue %BmTriVal %val, 0
  %vs1 = extractvalue %BmTriVal %val, 1
  %vs2 = extractvalue %BmTriVal %val, 2
  %d0 = getelementptr inbounds %BmTriVal, ptr %dp, i32 0, i32 0
  %d1 = getelementptr inbounds %BmTriVal, ptr %dp, i32 0, i32 1
  %d2 = getelementptr inbounds %BmTriVal, ptr %dp, i32 0, i32 2
  store double %vs0, ptr %d0
  store i32 %vs1, ptr %d1
  store i8 %vs2, ptr %d2
  %res = call %BmArrView @__bm_mk_arr_view(i8 5, i32 0, i32 %len, ptr %out_elems)
  ret %BmArrView %res
}

define internal i32 @__bm_flow_0(ptr %in_arr, ptr %out_ptr) nounwind nofree nosync willreturn "no-builtins" {
entry:
  %eval21 = alloca %BmTriVal
  %fgep0 = getelementptr inbounds %BmTriVal, ptr %in_arr, i32 0
  %ftv1 = load %BmTriVal, ptr %fgep0
  %ftag2 = extractvalue %BmTriVal %ftv1, 2
  %fisn3 = icmp eq i8 %ftag2, 3
  %fdv4 = extractvalue %BmTriVal %ftv1, 0
  %ffn5 = call i1 @__bm_f64_is_finite(double %fdv4)
  %fok6 = and i1 %fisn3, %ffn5
  %fgok7 = and i1 true, %fok6
  %fgep8 = getelementptr inbounds %BmTriVal, ptr %in_arr, i32 1
  %ftv9 = load %BmTriVal, ptr %fgep8
  %ftag10 = extractvalue %BmTriVal %ftv9, 2
  %fisn11 = icmp eq i8 %ftag10, 3
  %fdv12 = extractvalue %BmTriVal %ftv9, 0
  %ffn13 = call i1 @__bm_f64_is_finite(double %fdv12)
  %fok14 = and i1 %fisn11, %ffn13
  %fgok15 = and i1 %fgok7, %fok14
  br i1 %fgok15, label %fast_entry_0, label %slow_entry_1
fast_entry_0:
  %fadd16 = fadd double %fdv12, %fdv4
  %ffin17 = call i1 @__bm_f64_is_finite(double %fadd16)
  %faok18 = and i1 true, %ffin17
  br i1 %faok18, label %fast_ret_2, label %slow_entry_1
fast_ret_2:
  %fnrm19 = call double @__bm_f64_norm_zero(double %fadd16)
  %fbox20 = call %BmTriVal @__bm_mk_num(double %fnrm19)
  store %BmTriVal %fbox20, ptr %out_ptr
  ret i32 0
slow_entry_1:
  %igep22 = getelementptr inbounds %BmTriVal, ptr %in_arr, i32 1
  %ival23 = load %BmTriVal, ptr %igep22
  %igep24 = getelementptr inbounds %BmTriVal, ptr %in_arr, i32 0
  %ival25 = load %BmTriVal, ptr %igep24
  %p26 = call %BmTriVal @__bm_prim_add(%BmTriVal %ival23, %BmTriVal %ival25)
  store %BmTriVal %p26, ptr %eval21
  %ev27 = load %BmTriVal, ptr %eval21
  store %BmTriVal %ev27, ptr %out_ptr
  ret i32 0
}

; Pointer-only C-ABI entry (never passes/returns structs by value; never unwinds)
define i32 @proto_fsm_eval(ptr %in, ptr %out) nounwind nofree nosync willreturn {
entry:
  %out_null = icmp eq ptr %out, null
  %in_null = icmp eq ptr %in, null
  %any_null = or i1 %out_null, %in_null
  br i1 %any_null, label %bad_ptr, label %run
bad_ptr:
  ret i32 -1
run:
  %st = call i32 @__bm_flow_0(ptr %in, ptr %out)
  ret i32 %st
}

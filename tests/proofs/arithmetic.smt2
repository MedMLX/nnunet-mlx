(set-logic QF_FPBV)
(set-option :produce-models true)

; A host probability winner outside the output dtype used to wrap to zero.
(push)
(define-fun winner () (_ BitVec 17) #b10000000000000000)
(define-fun stored () (_ BitVec 16) ((_ extract 15 0) winner))
(echo "exclusive class 65536 becomes background when cast to uint16")
(assert (= stored #x0000))
(check-sat)
(pop)

; Nearest selection should copy a label ID. Binary64 loses its low bit here.
(push)
(define-fun label () (_ BitVec 64) #x0020000000000001)
(define-fun widened () Float64 ((_ to_fp_unsigned 11 53) RNE label))
(define-fun narrowed () (_ BitVec 64) ((_ fp.to_ubv 64) RNE widened))
(echo "float64 nearest resampling can change an integer label")
(assert (distinct narrowed label))
(check-sat)
(get-value (label narrowed))
(pop)

; The strict legacy threshold can leave a voxel unassigned at an exact tie.
(push)
(define-fun half () Float64 ((_ to_fp 11 53) #x3fe0000000000000))
(define-fun one () Float64 ((_ to_fp 11 53) #x3ff0000000000000))
(echo "two equal linear weights leave the strict threshold unassigned")
(assert (not (or (fp.gt half half) (fp.gt (fp.sub RNE one half) half))))
(check-sat)
(pop)

; With FP16 running addition, grouping folds changes the result.
(push)
(define-fun a () Float16 ((_ to_fp 5 11) #x6800))
(define-fun b () Float16 ((_ to_fp 5 11) #x3c00))
(define-fun c () Float16 ((_ to_fp 5 11) #xe800))
(define-fun forward-sum () Float16 (fp.add RNE (fp.add RNE a b) c))
(define-fun regrouped-sum () Float16 (fp.add RNE a (fp.add RNE b c)))
(echo "half fold summation has a counterexample to associativity")
(assert (not (fp.eq forward-sum regrouped-sum)))
(check-sat)
(get-value (forward-sum regrouped-sum))
(pop)

; Resizing two source vertices to ten, target index six is four-fifths toward
; the upper vertex. The second class wins at both vertices, but ties after
; interpolation and FP16 rounding, so the earlier class wins at that output.
(push)
(define-fun zero () Float16 (_ +zero 5 11))
(define-fun one-subnormal () Float16 ((_ to_fp 5 11) #x0001))
(define-fun a-upper () Float16 ((_ to_fp 5 11) #x67ff))
(define-fun b-upper () Float16 ((_ to_fp 5 11) #x6800))
(define-fun half () Float64 ((_ to_fp 11 53) #x3fe0000000000000))
(define-fun one () Float64 ((_ to_fp 11 53) #x3ff0000000000000))
(define-fun two () Float64 ((_ to_fp 11 53) #x4000000000000000))
(define-fun ten () Float64 ((_ to_fp 11 53) #x4024000000000000))
(define-fun center () Float64 ((_ to_fp 11 53) #x401a000000000000))
(define-fun w () Float64 (fp.sub RNE (fp.mul RNE center (fp.div RNE two ten)) half))
(define-fun interpolate ((a Float16) (b Float16)) Float16
  ((_ to_fp 5 11) RNE
    (fp.add RNE
      (fp.mul RNE ((_ to_fp 11 53) RNE a) (fp.sub RNE one w))
      (fp.mul RNE ((_ to_fp 11 53) RNE b) w))))
(echo "one class leads on every source vertex but loses a rounded target tie")
(assert (and (fp.lt zero one-subnormal) (fp.lt a-upper b-upper)
             (fp.eq (interpolate zero a-upper) (interpolate one-subnormal b-upper))))
(check-sat)
(get-value ((interpolate zero a-upper) (interpolate one-subnormal b-upper)))
(pop)

; The old device comparison converted the float32 limit to the score dtype.
(push)
(define-fun wide-bound () Float32 ((_ to_fp 8 24) #x7d7fffff))
(define-fun half-bound () Float16 ((_ to_fp 5 11) RNE wide-bound))
(echo "a float32 range limit rounded to half can admit infinite logits")
(assert (fp.leq (_ +oo 5 11) half-bound))
(check-sat)
(pop)

; FP64 operations in nearest_axis_indices for source length 2, target
; length 49 and center plane 24. Exact rational arithmetic lands at 1.
(push)
(define-fun one () Float64 ((_ to_fp 11 53) #x3ff0000000000000))
(define-fun two () Float64 ((_ to_fp 11 53) #x4000000000000000))
(define-fun forty-nine () Float64 ((_ to_fp 11 53) #x4048800000000000))
(define-fun index-plus-half () Float64 ((_ to_fp 11 53) #x4038800000000000))
(define-fun half () Float64 ((_ to_fp 11 53) #x3fe0000000000000))
(define-fun coordinate () Float64
  (fp.add RNE (fp.sub RNE (fp.mul RNE (fp.div RNE two forty-nine) index-plus-half) half) half))
(echo "binary64 and rational half-pixel grids can disagree at a boundary")
(assert (and (fp.leq (_ +zero 11 53) coordinate) (fp.lt coordinate one)))
(check-sat)
(get-value (coordinate))
(pop)

; When exp(-x) is the float32 immediately below 1, the sum rounds up
; to 2. The resulting sigmoid is exactly 0.5 even for positive x.
(push)
(define-fun one () Float32 ((_ to_fp 8 24) #x3f800000))
(define-fun half () Float32 ((_ to_fp 8 24) #x3f000000))
(define-fun exponent () Float32 ((_ to_fp 8 24) #x3f7fffff))
(define-fun probability () Float32 (fp.div RNE one (fp.add RNE one exponent)))
(echo "a positive region logit can land on the inactive sigmoid tie")
(assert (and (fp.lt exponent one) (fp.eq probability half)))
(check-sat)
(get-value (probability))
(pop)

; FP32 normalized scores are rounded back to FP16 before selecting labels.
(push)
(define-fun first () Float16 ((_ to_fp 5 11) #x3f00))
(define-fun second () Float16 ((_ to_fp 5 11) #x3f01))
(define-fun weight () Float16 ((_ to_fp 5 11) #x3e00))
(define-fun normalize ((score Float16)) Float16
  ((_ to_fp 5 11) RNE
    (fp.div RNE ((_ to_fp 8 24) RNE score) ((_ to_fp 8 24) RNE weight))))
(echo "normalization and half rounding can change the winning class")
(assert (and (fp.lt first second) (fp.eq (normalize first) (normalize second))))
(check-sat)
(get-value ((normalize first) (normalize second)))
(pop)

; The two adjacent rounded exp(-x) values around the strict sigmoid decision.
(push)
(define-fun one () Float32 ((_ to_fp 8 24) #x3f800000))
(define-fun half () Float32 ((_ to_fp 8 24) #x3f000000))
(define-fun inactive () Float32 ((_ to_fp 8 24) #x3f7fffff))
(define-fun active () Float32 ((_ to_fp 8 24) #x3f7ffffe))
(define-fun sigmoid ((exponent Float32)) Float32 (fp.div RNE one (fp.add RNE one exponent)))
(echo "the rounded sigmoid selects exactly one side of the adjacent exp values")
(assert (not (and (fp.eq (sigmoid inactive) half) (fp.gt (sigmoid active) half))))
(check-sat)
(pop)

; Converting the int32 upper limit to float32 rounds up to 2^31.
(push)
(define-fun limit () Float32 ((_ to_fp 8 24) RNE 2147483647.0))
(define-fun out-of-range () Float32 ((_ to_fp 8 24) #x4f000000))
(echo "a float32 comparison can hide a label beyond the int32 limit")
(assert (and (fp.eq limit out-of-range) (not (fp.gt out-of-range limit))))
(check-sat)
(pop)

; The native NIfTI read can omit a binary64 temporary for finite float32.
; Use term equality so the signed zero bit must survive too.
; Lower these conversion and division identities directly to Boolean circuits
; to keep the universal checks fast under shared CPU load.
(push)
(declare-const stored Float32)
(assert (not (fp.isNaN stored)))
(assert (not (fp.isInfinite stored)))
(define-fun widened () Float64 ((_ to_fp 11 53) RNE stored))
(echo "binary64 staging preserves all finite binary32 values including signed zero")
(assert (not (= stored ((_ to_fp 8 24) RNE widened))))
(check-sat-using (then simplify fpa2bv simplify bit-blast aig sat))
(pop)

; Signed and unsigned 32-bit integers remain exact in binary64.
; Casting directly to intensity float32 must round the same way.
(push)
(declare-const stored (_ BitVec 32))
(define-fun widened () Float64 ((_ to_fp 11 53) RNE stored))
(echo "signed int32 casts directly to binary32 with the same rounding")
(assert (not (= ((_ to_fp 8 24) RNE stored) ((_ to_fp 8 24) RNE widened))))
(check-sat-using (then simplify fpa2bv simplify bit-blast aig sat))
(pop)

(push)
(declare-const stored (_ BitVec 32))
(define-fun widened () Float64 ((_ to_fp_unsigned 11 53) RNE stored))
(echo "unsigned int32 casts directly to binary32 with the same rounding")
(assert (not (= ((_ to_fp_unsigned 8 24) RNE stored) ((_ to_fp 8 24) RNE widened))))
(check-sat-using (then simplify fpa2bv simplify bit-blast aig sat))
(pop)

; Division by a float32 one preserves finite scores, including signed zero.
(push)
(declare-const score Float16)
(assert (not (or (fp.isNaN score) (fp.isInfinite score))))
(define-fun one () Float32 ((_ to_fp 8 24) #x3f800000))
(define-fun mean () Float32 (fp.div RNE ((_ to_fp 8 24) RNE score) one))
(echo "a one-fold float16 mean equals the fold bit for bit")
(assert (distinct score ((_ to_fp 5 11) RNE mean)))
(check-sat-using (then simplify fpa2bv simplify bit-blast aig sat))
(pop)

(push)
(declare-const score Float32)
(assert (not (or (fp.isNaN score) (fp.isInfinite score))))
(define-fun one () Float32 ((_ to_fp 8 24) #x3f800000))
(echo "a one-fold float32 mean equals the fold bit for bit")
(assert (distinct score (fp.div RNE score one)))
(check-sat-using (then simplify fpa2bv simplify bit-blast aig sat))
(pop)

; A single-tile window has exactly one positive Gaussian contribution.
(push)
(declare-const weight Float16)
(assert (and (fp.gt weight (_ +zero 5 11)) (not (fp.isInfinite weight))))
(echo "the one-tile normalizer equals its positive half-precision Gaussian weight")
(assert (distinct weight (fp.add RNE (_ +zero 5 11) weight)))
(check-sat)
(pop)

; Applying and then dividing the weight cannot cancel across half rounding.
(push)
(define-fun weight () Float32 ((_ to_fp 8 24) #x33800000))
(define-fun score () Float32 ((_ to_fp 8 24) #x3f000000))
(define-fun product () Float16 ((_ to_fp 5 11) RNE (fp.mul RNE score weight)))
(define-fun normalized () Float16
  ((_ to_fp 5 11) RNE (fp.div RNE ((_ to_fp 8 24) RNE product) weight)))
(echo "half rounding can erase a weighted one-tile score before normalization")
(assert (distinct normalized ((_ to_fp 5 11) RNE score)))
(check-sat)
(pop)

; A same-grid prediction can compare finite binary16 scores as integers.
(push)
(declare-const first (_ BitVec 16))
(declare-const second (_ BitVec 16))
(define-fun score ((bits (_ BitVec 16))) Float16 ((_ to_fp 5 11) bits))
(define-fun order-key ((bits (_ BitVec 16))) (_ BitVec 16)
  (ite (= (bvand bits #x8000) #x0000) (bvadd #x8000 bits)
    (bvsub #x8000 (bvand bits #x7fff))))
(assert (not (or (fp.isNaN (score first)) (fp.isInfinite (score first))
                 (fp.isNaN (score second)) (fp.isInfinite (score second)))))
(echo "integer keys preserve finite binary16 order and ties including signed zero")
(assert (or (distinct (bvult (order-key first) (order-key second))
                      (fp.lt (score first) (score second)))
            (distinct (= (order-key first) (order-key second))
                      (fp.eq (score first) (score second)))))
(check-sat)
(pop)

(push)
(declare-const first (_ BitVec 32))
(declare-const second (_ BitVec 32))
(define-fun score ((bits (_ BitVec 32))) Float32 ((_ to_fp 8 24) bits))
(define-fun order-key ((bits (_ BitVec 32))) (_ BitVec 32)
  (ite (= (bvand bits #x80000000) #x00000000) (bvadd #x80000000 bits)
    (bvsub #x80000000 (bvand bits #x7fffffff))))
(assert (not (or (fp.isNaN (score first)) (fp.isInfinite (score first))
                 (fp.isNaN (score second)) (fp.isInfinite (score second)))))
(echo "integer keys preserve finite binary32 order and ties including signed zero")
(assert (or (distinct (bvult (order-key first) (order-key second))
                      (fp.lt (score first) (score second)))
            (distinct (= (order-key first) (order-key second))
                      (fp.eq (score first) (score second)))))
(check-sat)
(pop)

(push)
(declare-const bits (_ BitVec 16))
(define-fun score () Float16 ((_ to_fp 5 11) bits))
(echo "the sign-free half word is at least 0x7c00 exactly for nonfinite scores")
(assert (distinct (bvuge (bvand bits #x7fff) #x7c00)
                  (or (fp.isNaN score) (fp.isInfinite score))))
(check-sat)
(pop)

; On the tested Metal path, a binary32 subnormal can become zero during
; interpolation. Losing the strict increase changes the winning channel.
(push)
(define-fun zero () Float32 (_ +zero 8 24))
(define-fun subnormal () Float32 ((_ to_fp 8 24) #x00000001))
(define-fun flushed () Float32 (ite (fp.isSubnormal subnormal) zero subnormal))
(echo "flushing a positive binary32 subnormal can change the winning class")
(assert (and (fp.lt zero subnormal) (fp.eq zero flushed)))
(check-sat)
(pop)

; First sample of a 1-to-3 half-pixel resize. The addition of the
; original pad rounds before the coefficient indices are translated.
(push)
(define-fun half () Float64 ((_ to_fp 11 53) #x3fe0000000000000))
(define-fun third () Float64 ((_ to_fp 11 53) #x3fd5555555555555))
(define-fun two () Float64 ((_ to_fp 11 53) #x4000000000000000))
(define-fun ten () Float64 ((_ to_fp 11 53) #x4024000000000000))
(define-fun twelve () Float64 ((_ to_fp 11 53) #x4028000000000000))
(define-fun coordinate () Float64 (fp.sub RNE (fp.mul RNE half third) half))
(echo "adding two directly can change a cubic sample's binary64 phase")
(assert (distinct (fp.sub RNE (fp.add RNE coordinate twelve) ten)
                  (fp.add RNE coordinate two)))
(check-sat)
(pop)

; Unsigned cascade labels must survive int32 narrowing as nonnegative values.
(push)
(declare-const input (_ BitVec 64))
(define-fun narrowed () (_ BitVec 32) ((_ extract 31 0) input))
(define-fun preserves-label () Bool
  (and (bvsge narrowed #x00000000) (= ((_ zero_extend 32) narrowed) input)))
(echo "the nonnegative int32 range exactly characterizes lossless cascade label narrowing")
(assert (distinct (bvule input #x000000007fffffff) preserves-label))
(check-sat)
(pop)

(push)
(define-fun input () (_ BitVec 64) #x0000000080000000)
(define-fun narrowed () (_ BitVec 32) ((_ extract 31 0) input))
(echo "a cascade label of 2^31 becomes negative when narrowed without a range check")
(assert (bvslt narrowed #x00000000))
(check-sat)
(pop)

; The reductions propagate NaNs, and the starting extrema admit empty arrays.
(push)
(declare-const left Float32)
(declare-const right Float32)
(define-fun zero () Float32 (_ +zero 8 24))
(define-fun one () Float32 ((_ to_fp 8 24) #x3f800000))
(define-fun finite ((value Float32)) Bool
  (not (or (fp.isNaN value) (fp.isInfinite value))))
(define-fun has-nan () Bool (or (fp.isNaN left) (fp.isNaN right)))
(define-fun minimum () Float32
  (ite has-nan (_ NaN 8 24) (fp.min zero (fp.min left right))))
(define-fun maximum () Float32
  (ite has-nan (_ NaN 8 24) (fp.max one (fp.max left right))))
(define-fun valid ((value Float32)) Bool (and (fp.leq zero value) (fp.leq value one)))
(echo "NaN-propagating extrema preserve the probability finite-value and range decisions")
(assert (or
  (distinct (and (finite left) (finite right)) (and (finite minimum) (finite maximum)))
  (distinct (and (valid left) (valid right)) (and (fp.leq zero minimum) (fp.leq maximum one)))))
(check-sat)
(pop)

(push)
(declare-const total Float32)
(declare-const probability Float32)
(define-fun zero () Float32 (_ +zero 8 24))
(define-fun one () Float32 ((_ to_fp 8 24) #x3f800000))
(define-fun upper () Float32 ((_ to_fp 8 24) #x4b800000))
(assert (and (fp.leq zero total) (fp.leq total upper)
             (fp.leq zero probability) (fp.leq probability one)))
(define-fun next () Float32 (fp.add RNE total probability))
(echo "the ordered probability sum stays finite and nonnegative")
(assert (not (and (fp.leq zero next) (fp.leq next upper))))
(check-sat-using (then simplify fpa2bv simplify bit-blast aig sat))
(pop)

(push)
(declare-const left (_ BitVec 16))
(declare-const right (_ BitVec 16))
(define-fun maximum () (_ BitVec 16) (ite (bvuge left right) left right))
(echo "the unsigned label maximum detects any invalid label in the retained output")
(assert (distinct (= maximum #xffff) (or (= left #xffff) (= right #xffff))))
(check-sat)
(pop)

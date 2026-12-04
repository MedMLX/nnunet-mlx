(set-logic ALL)

; An eight-product Metal fragment keeps the same lane within the 1- or 8-wide
; channel block. A step may wrap the tap and advance the channel block.
(push)
(declare-const width Int)
(declare-const taps Int)
(declare-const block Int)
(declare-const tap Int)
(declare-const lane Int)
(declare-const wraps Int)
(declare-const next-tap Int)
(assert (or (= width 1) (= width 8)))
(assert (and (> taps 0) (<= 0 tap) (< tap taps) (<= 0 lane) (< lane width)))
(define-fun step () Int (div 8 width))
; Euclidean quotient and remainder of the updated tap.
(assert (= (+ tap step) (+ (* wraps taps) next-tap)))
(assert (and (<= 0 next-tap) (< next-tap taps)))
(define-fun start () Int (+ (* width (+ (* block taps) tap)) lane))
(define-fun next () Int (+ (* width (+ (* (+ block wraps) taps) next-tap)) lane))
(echo "advancing cached convolution offsets preserves the eight-product order")
(assert (not (= next (+ start 8))))
(check-sat)
(pop)

; Prove one axis of a window on an explicitly padded input. The window count
; admits an output exactly when the complete receptive field fits the interval.
(push)
(declare-const padded Int)
(declare-const kernel Int)
(declare-const stride Int)
(declare-const output Int)
(declare-const last-output Int)
(declare-const tap Int)
(assert (> stride 0))
(assert (and (<= 0 output last-output) (<= 0 tap) (< tap kernel)))
(assert (<= (+ (* last-output stride) kernel) padded))
(define-fun input () Int (+ (* output stride) tap))
(echo "each tap of a valid convolution window indexes the padded grid")
(assert (not (and (<= 0 input) (< input padded))))
(check-sat)
(pop)

; Virtual and explicitly stored padding have the same interior index. For an
; out-of-image coordinate the stored halo and the virtual halo are both +0.
(push)
(declare-const width Int)
(declare-const pad Int)
(declare-const padded-coordinate Int)
(assert (and (> width 0) (<= 0 pad) (<= 0 padded-coordinate)
             (< padded-coordinate (+ width (* 2 pad)))))
(define-fun image-coordinate () Int (- padded-coordinate pad))
(define-fun stored-interior () Bool (<= pad padded-coordinate (- (+ pad width) 1)))
(define-fun virtual-interior () Bool (and (<= 0 image-coordinate) (< image-coordinate width)))
(echo "stored and virtual halos classify every coordinate identically")
(assert (not (= stored-interior virtual-interior)))
(check-sat)
(pop)

; The old packed kernel initialized one entry per thread. A 5x5x5 kernel on a
; small output selects 64 threads. Lane offsets starting at zero reach tap 64.
(push)
(declare-const tap Int)
(define-fun taps () Int (* 5 5 5))
(define-fun threads () Int (* 2 32))
(assert (= tap (* 8 8)))
(assert (and (<= threads tap) (< tap taps)))
(echo "a 5x5x5 convolution could read an uninitialized cached tap offset")
(check-sat)
(pop)

; With an odd kernel and symmetric half-kernel padding, the convolution's
; output width is ceil(width/stride). The stride-matched unpadded average
; pool has floor(width/stride) outputs. Model both via Euclidean division.
(push)
(declare-const width Int)
(declare-const stride Int)
(declare-const quotient Int)
(declare-const remainder Int)
(assert (and (> stride 0) (>= width stride) (<= 0 remainder) (< remainder stride)))
(assert (= width (+ (* stride quotient) remainder)))
(define-fun conv-width () Int (+ quotient (ite (= remainder 0) 0 1)))
(echo "a strided residual shortcut matches its convolution on divisible input widths")
(assert (not (= (= conv-width quotient) (= remainder 0))))
(check-sat)
(pop)

; A width-three input makes two convolution positions and one pooled position.
; Arrays can broadcast these different widths even though they describe different grids.
(push)
(define-fun stride () Int 2)
(define-fun input () Int 3)
(define-fun conv () Int (div (+ input (- stride 1)) stride))
(define-fun skip () Int (div input stride))
(echo "broadcastable residual operands can occupy different grids")
(assert (and (= skip 1) (= conv 2)))
(check-sat)
(pop)

; Interleave the source and kernel axes of a stride-equals-kernel transpose.
(push)
(declare-const width Int)
(declare-const kernel Int)
(declare-const input Int)
(declare-const tap Int)
(assert (and (> kernel 0) (<= 0 input) (< input width) (<= 0 tap) (< tap kernel)))
(define-fun index () Int (+ (* input kernel) tap))
(echo "interleaving input and tap axes stays inside the transpose output")
(assert (not (and (<= 0 index) (< index (* width kernel)))))
(check-sat)
(pop)

; MLX 0.32.5 uses N*H*W >= 4096 to select Winograd for eligible 2D convolutions.
(push)
(define-fun height () Int 32)
(define-fun width () Int 32)
(define-fun winograd-spatial ((batch Int)) Bool (>= (* batch height width) 4096))
(echo "a 32x32 activation can cross the Winograd dispatch threshold when batched")
(assert (and (not (winograd-spatial 1)) (winograd-spatial 4)))
(check-sat)
(pop)

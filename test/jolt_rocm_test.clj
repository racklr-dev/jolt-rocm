(require '[jolt.rocm :as r]
         '[jolt.ffi])
(defn check [label ok]
  (prn (if ok "PASS" "FAIL") label)
  (when-not ok (System/exit 1)))
(r/init!)
(let [n 1024
      a (double-array n) b (double-array n)
      ha (jolt.ffi/alloc (* 4 n)) hb (jolt.ffi/alloc (* 4 n))]
  (dotimes [i n] (aset a i (rand)) (aset b i (rand)))
  (dotimes [i n]
    (jolt.ffi/write ha :float (aget a i) (* 4 i))
    (jolt.ffi/write hb :float (aget b i) (* 4 i)))
  (let [da (r/alloc! (* 4 n)) db (r/alloc! (* 4 n)) dc (r/alloc! (* 4 n)) do (r/alloc! 4)]
    (r/copy-h2d! da ha (* 4 n)) (r/copy-h2d! db hb (* 4 n))
    (r/vadd! dc da db n)
    (let [oc (r/copy-d2h! dc (* 4 n))]
      (dotimes [i n]
        (check (str "vadd " i) (< (Math/abs (- (jolt.ffi/read oc :float (* 4 i)) (+ (aget a i) (aget b i)))) 1e-4))))
    (r/rsum! do da n)
    (let [os (r/copy-d2h! do 4) s (reduce + a)]
      (check "rsum" (< (Math/abs (- (jolt.ffi/read os :float 0) s)) 1e-2)))
    (r/free! da) (r/free! db) (r/free! dc) (r/free! do)))
  (let [m 4 k 4 n2 4
        am (double-array (* m k)) bm (double-array (* k n2))
        ha (jolt.ffi/alloc (* 4 m k)) hb (jolt.ffi/alloc (* 4 k n2))]
    (dotimes [i (* m k)] (aset am i (rand)))
    (dotimes [i (* k n2)] (aset bm i (rand)))
    (dotimes [i (* m k)] (jolt.ffi/write ha :float (aget am i) (* 4 i)))
    (dotimes [i (* k n2)] (jolt.ffi/write hb :float (aget bm i) (* 4 i)))
    (let [da (r/alloc! (* 4 m k)) db (r/alloc! (* 4 k n2)) dc (r/alloc! (* 4 m n2))]
      (r/copy-h2d! da ha (* 4 m k)) (r/copy-h2d! db hb (* 4 k n2))
      (r/gemm! dc da db m n2 k)
      (let [oc (r/copy-d2h! dc (* 4 m n2))]
        (dotimes [i m]
          (dotimes [j n2]
            (let [ref (reduce + (map #(* (aget am (+ i (* k %))) (aget bm (+ (* j k) %))) (range k)))]
              (check (str "gemm " i j) (< (Math/abs (- (jolt.ffi/read oc :float (* 4 (+ i n2 j))) ref)) 1e-3)))))
        (r/free! da) (r/free! db) (r/free! dc)))))
(prn "ALL PASS")

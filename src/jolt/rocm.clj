(ns jolt.rocm
  "ROCm FFI bindings for Jolt: device buffers, hipBLAS gemm, and hiprtc-compiled
  kernels launched through the HIP module API.")

(defn- try-load [spec] (try (jolt.ffi/load-library spec) (catch Throwable _ nil)))

(defonce ^:private lib-hip (atom nil))
(defonce ^:private lib-rtc (atom nil))
(defonce ^:private lib-blas (atom nil))
(defonce ^:private syms (atom {}))
(defonce ^:private modules (atom {}))

(defmacro sym-fn [lib name at rt]
  (let [p (gensym 'p) f (gensym 'f) a (gensym 'args)]
    `(let [~p (jolt.ffi/find-symbol ~lib ~name)
           ~f (jolt.ffi/pointer-fn ~at ~rt)]
       (when-not ~p (throw (ex-info "symbol not found" {:symbol ~name})))
       (fn [& ~a] (apply ~f ~p ~a)))))

(defn init!
  "dlopen libamdhip64, libhiprtc, libhipblas from rocm-dir (default /opt/rocm/lib)."
  ([] (init! "/opt/rocm/lib"))
  ([dir]
   (when-not @lib-hip
     (reset! lib-hip (try-load (str dir "/libamdhip64.so")))
     (reset! lib-rtc (try-load (str dir "/libhiprtc.so")))
     (reset! lib-blas (try-load (str dir "/libhipblas.so")))
     (when-not (and @lib-hip @lib-rtc @lib-blas)
       (throw (ex-info "jolt.rocm: missing ROCm libs" {:dir dir})))
     (reset! syms
             {:malloc (sym-fn @lib-hip "hipMalloc" [:pointer :size_t] :int)
              :free (sym-fn @lib-hip "hipFree" [:pointer] :int)
              :htod (sym-fn @lib-hip "hipMemcpyHtoD" [:pointer :pointer :size_t] :int)
              :dtoh (sym-fn @lib-hip "hipMemcpyDtoH" [:pointer :pointer :size_t] :int)
              :memset (sym-fn @lib-hip "hipMemset" [:pointer :int :size_t] :int)
              :rtc-create (sym-fn @lib-rtc "hiprtcCreateProgram" [:pointer :pointer :pointer :int :pointer :pointer] :int)
              :rtc-compile (sym-fn @lib-rtc "hiprtcCompileProgram" [:pointer :int :pointer] :int)
              :rtc-codesize (sym-fn @lib-rtc "hiprtcGetCodeSize" [:pointer :pointer] :int)
              :rtc-code (sym-fn @lib-rtc "hiprtcGetCode" [:pointer :pointer] :int)
              :rtc-log (sym-fn @lib-rtc "hiprtcGetProgramLog" [:pointer :pointer] :int)
              :mod-load (sym-fn @lib-hip "hipModuleLoadData" [:pointer :pointer] :int)
              :mod-func (sym-fn @lib-hip "hipModuleGetFunction" [:pointer :pointer :pointer] :int)
              :mod-launch (sym-fn @lib-hip "hipModuleLaunchKernel" [:pointer :int :int :int :int :int :int :size_t :pointer :pointer :pointer] :int)
              :blas-create (sym-fn @lib-blas "hipblasCreate" [:pointer] :int)
              :sgemm (sym-fn @lib-blas "hipblasSgemm" [:pointer :int :int :int :int :int :pointer :pointer :int :pointer :int :pointer :pointer :int] :int)}))
   true))

(defn- cstr! [s]
  (let [b (.getBytes s "UTF-8") p (jolt.ffi/alloc (inc (alength b)))]
    (dotimes [i (alength b)] (jolt.ffi/write p :uint8 (aget b i) i))
    (jolt.ffi/write p :uint8 0 (alength b)) p))

(defn alloc! [nbytes]
  (init!)
  (let [p (jolt.ffi/alloc 8)]
    ((:malloc @syms) p nbytes)
    (jolt.ffi/read p :pointer)))

(defn free! [p] ((:free @syms) p))

(defn copy-h2d! [p hp n] ((:htod @syms) p hp n))

(defn copy-d2h! [p n]
  (let [h (jolt.ffi/alloc n)]
    ((:dtoh @syms) h p n)
    h))

(defn- compile-kernel! [name src]
  (init!)
  (let [s (cstr! src) prog (jolt.ffi/alloc 8)
        _1 ((:rtc-create @syms) prog s (cstr! name) 0 (jolt.ffi/alloc 8) (jolt.ffi/alloc 8))
        prog-val (jolt.ffi/read prog :pointer 0)
      _2 ((:rtc-compile @syms) prog-val 0 (jolt.ffi/alloc 8))
        cn (jolt.ffi/alloc 8) _3 ((:rtc-codesize @syms) prog-val cn)
        cbytes (jolt.ffi/read cn :size_t 0) cp (jolt.ffi/alloc cbytes) _4 ((:rtc-code @syms) prog cp)
        img (jolt.ffi/alloc 8) _5 (jolt.ffi/write img :pointer cp 0)
        mod (jolt.ffi/alloc 8) _6 ((:mod-load @syms) mod img)
        f (jolt.ffi/alloc 8)]
    ((:mod-func @syms) f mod (cstr! name))
    (let [fval (jolt.ffi/read f :pointer 0)]
      (swap! modules assoc name fval)
      fval)))

(defn kernel! [name src]
  (or (get @modules name) (compile-kernel! name src)))

(defn- launch-args [vals]
  (let [args (jolt.ffi/alloc (* 8 (count vals)))]
    (dotimes [i (count vals)]
      (let [slot (jolt.ffi/alloc 8) [ty v] (nth vals i)]
        (jolt.ffi/write slot (if (= ty :int) :int :pointer) v 0)
        (jolt.ffi/write args :pointer slot i)))
    args))

(def vadd-kernel
  "extern \"C\" __global__ void vadd(float* o, float* a, float* b, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=a[i]+b[i];}")

(def rsum-kernel
  "extern \"C\" __global__ void rsum(float* o, float* a, int n){__shared__ float s[256]; int i=blockIdx.x*blockDim.x+threadIdx.x; s[threadIdx.x]=i<n?a[i]:0.f; __syncthreads(); for(int k=blockDim.x>>1;k>0;k>>=1){if(threadIdx.x<k) s[threadIdx.x]+=s[threadIdx.x+k]; __syncthreads();} if(threadIdx.x==0) atomicAdd(o,s[0]);}")

(defn vadd! [out a b n]
  (let [f (kernel! "vadd" vadd-kernel)]
    ((:mod-launch @syms) f (inc (quot n 256)) 1 1 256 1 1 0 0
     (launch-args [[:ptr out] [:ptr a] [:ptr b] [:int n]]) 0)))

(defn rsum! [out a n]
  (let [f (kernel! "rsum" rsum-kernel)]
    ((:mod-launch @syms) f (inc (quot n 256)) 1 1 256 1 1 0 0
     (launch-args [[:ptr out] [:ptr a] [:int n]]) 0)))

(defn gemm! [c a b m n k]
  (init!)
  (let [h (jolt.ffi/alloc 8) alpha (jolt.ffi/alloc 4) beta (jolt.ffi/alloc 4)]
    (jolt.ffi/write alpha :float 1.0 0)
    (jolt.ffi/write beta :float 0.0 0)
    ((:blas-create @syms) h)
    ((:sgemm @syms) h 0 0 n m k alpha b n a k beta c n)
    (free! h)))

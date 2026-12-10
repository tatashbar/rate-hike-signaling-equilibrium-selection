while read r f; do
  ff=$(printf "%.4f" $f)
  for i in $(seq 1 60); do [ -f x_${r}_${ff}.npy ] && break; sleep 10; done
  python3 -I pcert_rho.py $r $f > pc_${r}_${f}.log 2>&1
done

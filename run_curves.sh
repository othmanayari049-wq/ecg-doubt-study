for s in 0 1 2; do python3 code/curves.py 1 $s; done
for s in 0 1 2; do for q in 0.1 0.25 0.5; do python3 code/curves.py $q $s; done; done

#!/bin/sh
# Tree-level samples for acceptance.py with MadGraph5_aMC v3.5.17: physics_gen.sh MG5_DIR RUN_DIR name...
MG=$1; RUN=$2; shift 2
for p in "$@"; do
  n=20000; dec=""
  case $p in
    vvh)   proc="mu+ mu- > vm vm~ h" ;;
    vvhh)  proc="mu+ mu- > vm vm~ h h" ;;
    vvhhh) proc="mu+ mu- > vm vm~ h h h"; n=5000 ;;
    vvww)  proc="mu+ mu- > vm vm~ w+ w-, w+ > j j, w- > j j"; n=5000 ;;
    vvzz)  proc="mu+ mu- > vm vm~ z z, z > l+ l-" ;;
    vvtt)  proc="mu+ mu- > vm vm~ t t~" ;;
    mmh)   proc="mu+ mu- > mu+ mu- h" ;;
  esac
  rm -rf $RUN/$p
  cat > $RUN/$p.cmd <<C
set automatic_html_opening False
set auto_update 0
set nb_core 1
set run_mode 0
import model sm-no_b_mass
generate $proc
output $RUN/$p -nojpeg
launch $RUN/$p -n r1
shower=OFF
detector=OFF
analysis=OFF
madspin=OFF
done
set ebeam1 5000
set ebeam2 5000
set lpp1 0
set lpp2 0
set nevents $n
set iseed 11
set no_parton_cut
$( [ $p = mmh ] && echo "set ptl 10
set etal 9
set mmll 150" )
set use_syst False
done
C
  nice -n 19 $MG/bin/mg5_aMC $RUN/$p.cmd > $RUN/$p.log 2>&1
  grep -E "Cross-section|Nb of events" $RUN/$p.log | tail -2 | sed "s/^/$p /"
done

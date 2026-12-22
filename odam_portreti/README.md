# Odam portreti (kod bilan)
Bitta 1080×1920 kadr; tasvirdagi odam o‘ylab topilgan. `src/human.py` Blender (`bpy`) Cycles bilan render qiladi.

- Tayyor olingan: MakeHuman bazaviy tana modeli va morflari hamda teri teksturasi (CC0, makehumancommunity/makehuman va abdulrehman043/humanforge).
- Kodda yaratilgan: yuz nisbatlari, soch, qosh, kiprik, soqol tolalari, ko‘zlar, teri materiali, sviter, yorug‘lik va kamera.

`pip install bpy scipy pillow`, so‘ng `MH=<makehuman>/makehuman/data HF=<humanforge>/assets/human EV=.15 python src/human.py portret.png 100 160`

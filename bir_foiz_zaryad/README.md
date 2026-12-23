# «1% zaryad»: 10 soniyalik 3D animatsiya

`bir_foiz_zaryad.mp4`: 1080×1920 (720p renderdan kattalashtirilgan), 24 kadr/s, ovozli. To'liq kod bilan yaratilgan.

- `src/char.py`: personaj, yuz ifodalari, cho'ziladigan qo'l (MakeHuman CC0 asosida)
- `src/rig.py`: soch, ko'z, teri, sviter; `src/room.py`: xona, mushuk, telefon, zaryadchi
- `src/shots.py`: 8 sahna va kamera; `src/audio.py`: musiqa va effektlar
- `src/preview.sh`: tez qoralama; `src/final.sh`: yakuniy render

Kerak: Python 3.13, `bpy numpy scipy pillow scikit-image`, ffmpeg, Inter shrifti va MakeHuman reposi (`MH` = uning `makehuman/data` papkasi).
Ishga tushirish: `cd src && TMPDIR=/papka PY=python bash final.sh`

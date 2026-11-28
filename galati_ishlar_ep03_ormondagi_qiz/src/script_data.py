# Episode 3 «O'rmondagi qiz» — scene table (text = exact narration script)
SCENES = [
 (1,  "k01",  "Uch do'st yo'qolgan Sardorni izlashdi."),
 (2,  "k02",  "Lekin o'rmondan boshqa kimdir chiqdi."),
 (3,  "k03",  "Mubosher yomg'ir ostida baqirdi: «Sardor! Qayerdasan?!»"),
 (4,  "k04",  "Javob bo'lmadi."),
 (5,  "k05",  ""),
 (6,  "k06",  "Doniyor qo'rqib pichirladi: «Bu Sardor emas.»"),
 (7,  "k07",  "Botir esa «Qochdik!» dedi."),
 (8,  "k08",  "Lekin Mubosher qochmadi."),
 (9,  "k09",  "Kurtkasini yechib, qaltirayotgan qizga yopdi."),
 (10, "k10",  "Ular qizni yerto'laga yashirishdi."),
 (11, "k11",  "Qiz bilagini ko'rsatdi: nol, yigirma yetti."),
 (12, "k12",  "Mubosher dedi: «Seni Yetti deymiz.»"),
 (13, "k13a", "Doniyor qo'shib qo'ydi: «Faqat ovqatimni yemasa bo'ldi.»"),
 (14, "k14",  "Botir kattalarga aytmoqchi edi."),
 (15, "k15a", "Shunda qiz birinchi marta gapirdi: «Yo'q. Yomon odamlar.»"),
 (16, "k16",  "Buni qo'rqinchli hikoya yoqtiradigan do'stingizga jo'nating."),
 (17, "k17",  "Shu payt Sardorning uyida telefon jiringladi."),
 (18, "k18",  "Go'shakda faqat nafas."),
 (19, "k19",  "Zulfiya opa so'radi: «Bolam, sanmisan?»"),
 (20, "k20",  ""),
 (21, "k21",  "Onasi endi bilardi: Sardor tirik."),
 (22, "k22",  "Yetti do'stmi, xavfmi?"),
 (23, "k23",  "Davomi bor — obuna bo'ling."),
]
SOUND_ONLY = {5: "after_word_of_scene_4", 20: "after_word_of_scene_19"}
def script_words():
    out=[]
    for sid, fr, txt in SCENES:
        toks=[t for t in txt.split() if t not in ("—","-")]
        for k,t in enumerate(toks): out.append({"scene":sid,"text":t,"first":k==0})
    return out

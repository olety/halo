"""Unicode 16.0.0 two-stage character-class and NFC quick-check tables read by ``byte_level_bpe.c``.

The "cased" table holds O200K/Tekken classes (bits 0-2) plus NFC_UNSAFE (bit 7); "qwen2" is projected via a
256-byte LUT. Both tables live in one SHA-256-verified lzma+base85 blob."""

import base64
import functools
import hashlib
import lzma

STAGE1_LEN = 4352
_SHAPE = (145, 148, 961, 992, "69a7e3bd1b17649262c9422f31cc746d3a96466122b8275d037003eb79a0bf60")
_BLOB_B85 = (
    "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;dF-^5?ufQ08&s2g!!AYfFY@A)+gXT23lVPjZ@SFx;a+`3Bgq)-krE;+{A2-c;`$e(<8GV8X-YbZ7=oq"
    "nOrp>iY^RTeI>2oQIXc+40H&_&+#Q3&c?QDgR3z+uI4V{euBFlrMw*Lj(?P^qOB(Djnlx}Db$m~Mc~>0HX#`sf`agWjBqU66E6(|?H~bh2YZ`Q"
    "R_Yr_v^{KLGYjj!m<vCRi%XhIXuV#=Z0O~LYq{@@1~qHl)MCOY$}oLw!H?8Qn18_;4;)89TCK&xW_Qwsqar-FxQqJSK5~}SRM;ae|I9wpqSGL~"
    "1%79fYuOoBitG4t8~zRvQ3cml*K+Z|U}1LtGSESy`)F_3F~00*w`TUy{fc*bt^wtCu=bYs*)aLo2edNH=HdY^i}@t^a3!CQ#y1KE!FeVf6PlV-"
    "V448t%c2h{{Yn1TPUucZ5r*zSGM7oOvwG<RVu>P+uUxtWJ9j%Z5fQDjA`Cs*98@yh%&}-O-rN^8pS><uO;I`9{rd0oAly5?hT=QRnKcM1f*ew&"
    "tM`0=--2Hx@-hsS&p#YniWK7n3ssYk=JxMW<<CK1h?d0v53jKITSa}n?5C7=X4O%q^^>mth4d(^0SKrpf?BvR9I=HRMw^2zWe0EZX5O5enmX6!"
    "o7LT%kBFycR;ecE0>Ou|lGtnigH&jlXYz=w=EdgDO)qKYTX*`T@0+^%9f`(xUTnhUEuD_r__-2FEk@zZ-*`U8o?oV#9Vln=VTHadS$`2xC}Et0"
    "^)qexo;vSpTEs+a*1XK?oxl)ad>CHTtxkSRzY2VLqL-ZN)&BFEoABw}U|a?(qFjfvY{RYY8|lVO=>?)LG&cTAgY+Q}_L+S`ApN$h9(L>Oev16V"
    ")>@i8h|C1O#i2klzIIfgfp<iw#ThpbfIxn>D})!AO%`VdDM+#MQ-%bd$qRJ`KaJ`{{Q`Amk!?L!$IXgu2_mm%S`mo`5Pr-8(G936zN1XnaeF9N"
    "FIDqgOVu(Il}zF(D!<Rpe%`1^nto5Ag%p1;M62I#*4pr5^O4#9fY$qNLEp*y;pxSQ!;ZB6<zOgFqXa+q3uc0=eVZ{RrN*JGt;fs+w`VPvRl6{f"
    "n9I|F0yBF0UKJ%nrRTcTo`91-T4yXsp*NXA7fsik5x4ei^n-RDS&oE4nPhSq#9{^_j%W`q@u%?0@D<xd&qoaZgpF9^*929~0ZIootjtkUD&C?m"
    ")%HIgLvZ^>;7#b~i<q6Elmg|sXt1x=o-G_<9e|cO)Cg(ST%wmvco7mgv&e=r;-}rnXjuBZ)_Q?WGR4Y0*rPOBDvT($f}<ej2oIEO-%9R};Ew8<"
    "w4<e*(N<rcMWEFuZ`)eKW8Ih|0~CCr$J2Mp*|H@nf>9=B*xbIy`%9=#ZATrx7t|v<gID{tU(4dwAj7#@kS7OhI?zufU%e`$X46|<F(GdHVs&zx"
    "dMLufFGT%UMA}nK&zKp9s$8^-0c99^%yRlYV1s%$IyI6IPp@!YRBZrAKxh*<g8*fw{5`LYs4U9|6zTr~q-mvS{-LoF@6+2C<_Yzx;s<}FpN28Q"
    "M-r)hNF3WK+2ZLffa13ShXpfjF0NME6YwIxDH!@!DzC(`WrnBeZz9V})cGtX1`j{oB6?XE>Z0uQJ<bjg^ZzTeCh{AQ?@yW0&)3?;2MG7l%NPgX"
    "LoqR>RKE&>st?VpMJzM<OklV9D37*|9E6Eb=VZi2C0Q4L^aD45*r|lO#E}zBPG2OGwl*5Anl5H15?s@xSc7G_UxpF~VWa2Myt$;Ce-IM@e93KP"
    "g&N$*op|$rcjDZ1z~^tSMLBz^LPE{)Fy*fH8JBgnS2WB-A^A<hckLpP;}fy63fh7H7eEvY`9!KqhK^q<BWbIKO%s_z!tF8F_stR?!s-S)s~JVX"
    "=^o1%^x=bHH`V#Jt4T53RC>Sp96D!=D_jT-w)ZrMw0fj$6ApN<KA&_@zUra5m_cER>vwk*IT)!#TNJP7_AqNmnM^zdwR60$lu-mC$~2cHWtK#?"
    "3spGT{Mv26UCXJE|DgWSi${<i&);;lPB||QB<V$UrcfG?#oLSgHw|Ei9G|(**`5f`_OZ(KaDsrZ(;9t+MrP(OUE@ysJo1)VbW>O<9Q=($ppWdw"
    "0w)Eq&0rDN{@z89&JT%9fhY83o!LP|XnzXlHV7>4N0G0=c6=;4&dus$Bnka)e*|>4g&TY~w5qj6Z(awd4@J?+7HG&fQ;Ma0H=b%u@M<^XG^i>P"
    "eOnPtw*xbE4fJC}Ms35aupMBjbHe4pmgOdX7KG}hZ?(aYa`UwO05V-ehOO+N{kthodbE;qend2=y?ox5p8|x|!6Aq+Ajd(5&ErFjhTUy_Qkv&|"
    "%L-BJN;N`(w~$>8HKqGi#rqGWD^cQ4S@u4n+`f8Ny^QH%(WdzphrL?WVW$`L=m<?|ViH*=f&GNxZFMyjR*9wZd8%5Zn)Tu(<9YD}cT9R#WT~G7"
    "IVtgHTUjVA^N4{pd(@-67zkdF*Sd&^?#^w3fXDe4h#81iIn%sa8n~A0NmX_z82j*(jfV)?Q$!8<bRaMDr`)Kt-&8Oiv>5P9Bw)C0({3TBE|W1S"
    "V;!Ae41+X^Yn{c()>w)5gAg^{tpMmxPlGZCWsDR(fS@{4tSDm)OK3GgItF;S50gE43Vpw;N4cijo$%rQ{Wo9e(NWX2P0>{p!_aky&#OzbGEzR*"
    "rj--(k|Lm6qbA&Cqq@?8PN@FR^x;+$pik|0{#E5YQ6uN<PCj6kSp9o(0Zs?J0%VLQECdT+)?j)Vljujg7A+AeE@lW!a1z~gQX1yu;L#&S1l>b^"
    "Oukc7YfH=<@c<_06*b^*VwoDyvrI?uAUVp2-s#;a674VuJmI~ijb`codSLut=sP;uIQRgIc!$?Wb2x>fM2ei#+l{l_LlNEoi#$|!!{AB&!~VkJ"
    "h%v3Q@yaD6wYN`Vh2#|OJao7w!<;g&$YdOAMwpYL$SCbbCY(S1Go)or;TD^Mi>wM^JIEOI3Nh$hQv9VKr~&!sz{=)z9hrcCTpBo`99Q=Q;vnl1"
    "-h5{Ck7v#Mo+mdzKfJ-@@Z|QrD;&C5u;8EXK$1YAoQ656Thu+q`>j!I=&JgAer`CQ6SDT>{>qGS3SX7Mh&wuPa#RUl9>dU)>BPj6PJ?p;>x?N9"
    "5lYeSge*F)qq+2JK2~aSc&3~b{V(YVMUkU%ZPA>6$W84ZpRAx(9wy;54w!!(>UXo+9Y4bI5emcEc=2CLhTN^yH5MQg{VKU!EK@EVfE&Y%<M`bg"
    "JdAuFq_f+4kgpWP>k)b-V{OWLJG<ljms5-rGa>928V4amS0tH1neQSmAQyo8FuMw%=bL(H{#qOYz^aA~D44hc$P`t91kH>d>Q}4J4nGA@#b0bv"
    "ori2c6F~$O^5n7zA&6jo=PPv}v9D(FXQ`&^><6!{m@-?f=}k57tbHZ)wYte(3DC(kGYqN%a*<Fc?i?RB|IQ=YS87Y&y>+Gf%q6(RwaL*cr>RCh"
    "21D}j24Y)ZJsyeVIKM0*K&=rlLS!FXn%&n`92W`M0T!nnW(<^GKf<MlmX?8N=fr(PH;vgx&lR=O2xK0|K>?Yz<QCFVCTHwnHDe~bcemc(ioT8c"
    "&&nUzQ!dKXRX|8|5WhC&$h~$fpW@D75gXPlh*)hH|E@qFRzytFgOxZ8t<eB|F$HOzNWhG^S}?MM4p>8-OqMqv*~G3w-6S$92B8$en%)I=!ak>L"
    "$Wu<%Em!`EGY1@1<U*x8e9PA1Lf83y3p;C3>?fuenR@NqYBO*DD|q1dU@R>jqf96cMgeiau2;}^Mp36WwR#yty4M~1VhZaes8Z%o8!Sz%zP|6&"
    "kHWL)4L|xYX9?N^ewJ#>2y&c|3-bKTmC~>$Tfgu@HdD7JWU$>^x)dY^xd618Bp+9oN3=(@nDmoBQgIG&E5OI*n7_-C`ttw{MOS@)@DC=u-)#QO"
    "9BO-g;S|k4=+Kv+x$aTR1M+hSmO(Je;^c@IXQ96%NLDEW-TO~Q@&=)!#K!QGsma84bNhr8_*c|XZ*+!<8P-Zt>*yZP2g6Pfa%LnN^?19?_VU*#"
    "&;Al?Sculr2XOXgEshxMEJ2onC6(#iVq`#9#*KGk_SbGfXvw7H+-3eKB|)uU4a$f+S}r(Y3f|ZvH_CGHw5C&ER;R1>snV3?Q#E>ctFW@<nnmso"
    "-}k~=;N4(&XN3yhwlZRvbp+k)UBNbt)h=v=O<Q@#1-^+bOse46FGUx@ZU8@h(bOnSguOqRZ$m~s@Qq_o3_M}z?)qf)j^cRexkqY7(C{<8G?SR;"
    "5kW)4Iw5f`nE{UuZzf(y$K5q2%$3-*k$1?7|49{r<BX>NcD6e@aAO7-XmPn<@i(dEWoIKC4ZitgNKY3?hAY+x3{!wziaDh=R7Tp=6cCnz2q?e6"
    "I41%7;DI1~3?lLzIC||y4S^~e5=HayjsOayC0h9wKdJE3N67@EFJ7F4kY0VtYudeWP<;9tsskXNpN^MkA*iPwtPodE?h`7j%qsN^BiaK)=QlI%"
    "xGo}&!8$N-njY~D^mjqOe?LF<#^fBJy*Uo3VN|mC-v60^stk2?r+r=>H;1WeDacw3j<yvgJD1Fx7VO^6X?)cDm`AHx#leXKxaEt4AmD`bzNtz("
    "NqxOV=hP)(Ju|=65|5xO<%O>_ye`?h7>ffh*t-z2!k;u}<=L@-OH^P&Ogs*0DQK~ocVW5mR@(Sd9;^e2TBZ27lSEdG&(4C#k-A63En|q}y&aiq"
    "@W&Pg-a)8HG2#>6TMNTZT94Mp*PcqfRgR<MBU>Y0X3D3<iid*N$RwC7nD=b{cPdtf(&tPiS)WzAk#pQBPaalvk(Gq`CJ}2@_DQCApDYjoJHb}l"
    "FqpbT-bGk>BJe0uDH-Ack{x{u4+de#Rx*?QJ)*@H&gSt(gucSD)sDJiu1qu`=Wc0z(ZWREyf9i6a$b)shya<N7n8uz=lFs2+LS07zV-I8!Mgg@"
    "yFWe=uan}+gvr3X%%L{=WQ7deG>ZK2^?0u+U_^sp*0pE_NeT_FGGg>lB=#V8-t4y8aoH<MV-f&*A?B`PInN^0Yew<pMZ?maqM}9_kiAACZZXZb"
    "2?wTr)P@i?7B;Yrtw^V7$;Y7RJ+(+o1$1tETTLD~W_ALVm`v0ZgmRwhLJ5h{|5vljbVx@9{<2vFV!G$51jEJLPkCZ&qV3#N*sMYnwjdpj(HwMg"
    "(gXLDZ&lx&b%W_<Lu_W(@FC?RWNL{Vw8a(t8Bn#jv<OiW>B=5ln#;K!>6iqL)K}6~cB#`9L5w9}{cOn}@Qdf+12?naTNq_o9f1xc!#X;N2lL*2"
    "G{1v_F4jxz1+XYK4gp593eaOK`1?L=rkCicz?dMB02O#H<CrWvHg93vF#KS&o#$%h>%C$`u7RJts>KU+TVn*}wm>*TU)s=}ze}?Bc?(9U!XQZ0"
    "nLN{_&NL%os&bmBB^?Nclua-xmODJboU6R&`P3t_>$otS`P==-6}1_92%z!GU2TVsNPC1Mrf3!9`+yD5SM|Cah1o8Ugp}CNKq@zOU(iw7x;9GS"
    ">H~*IlgtmPJ(iUOGNl<=iEjDP_F!Z_e|&tP1$+4XQ%5sxz$*Az^w1RX05i(j^~Ms+XAZj8H|#i%152j73f-b&<IFBLCp{p{uOAF9wL3GuW-kZ-"
    "At*^gDYuIKx$Putef|-(sfOYLWz})wyoaXWg)9Qz$DjX7VH0F;0<|SczA2hjsYs}abO@`5bag8zqv`yOht_(Qt@{LUdN)<uvhP${b`+#lVNfDJ"
    "hTl=&1R8P~)wB&pt7n%OoOibSO<km2glQCag!4W0%_v>|#Cbc_<a$V2)ZgOpmQ&r^{q*)eXF36}NPVN7n?snMRh{c+RW)N8r@x&JF+F?Z?)d5f"
    "!#6#Ifh@5sfJ4@q*oJaPwu1T!LK6tux0r0B1o9qQZ1}!N{|YsStAE)j1E*|eqQshw`yEf-*lz)OVq#%`e>G{$$Q^g>8(k(Y=3ZW#&kmy~pX0U1"
    "`lpOHe!Q&nMt#$q(?G?%#Q!8(d6*!*SWt@Cy8snyFK=AjdxaJ>b<Odg|EN84&{TF|u-KpOm{R}Fl|csi&wh(<N$dvC1IgjETmaUnLI)>N{KP0y"
    "+IKM4G)%yG4mjW^1Y%z$&NX#h0&N4InjOKhO2<O@%QZsy^XKVi8qMOxK8lf&0jU<UID~6^USsQ%9eQ{?x4P1y#lKO6qC~v_p89S|^orYqHkPL_"
    "UsZVTY9p>+lF{D(SaLXjUkyAy1+J@F4PW)SE3}rdi{m1W9G*y6k>Eci{kqJm>X`P?J6i9LB?B|kP+yrytGxYF`!~t+dwK5#SnmLe{^XW+LwVi4"
    "%$W~1R9kNyk<*CxpDvq#1!H4s^!qb3|BFc<>kG5#IresYO0|Zxc*XlA&VFn~<Y9$?|GD_hvfo^Fy`6?%1xVc@{TP;TG-pwEL8h_d1;QHyam!`d"
    "oIneqINyM8>7@cyZkvdZ*4QpUZZ>_=#*CkGb_5Y3(%9;<%$cD9fXOFaQa!<A-!1D?otOA2-459%`MzI?L^3~dPJcKysp5PLQ-`1=N6`eK7H^3M"
    "F>OQ~KFF9gGZrc-5W2SmqlyX+4}o8t7np@j6T|-GUsQK%aA7D+U*)JWmEK8fDMQizDsa|cM1ITS4wI(`D8E%H#Yk@D@u*%zs!DmIQC%?^{j(^-"
    "?RV<1rID<?KW~Z_1oX|-6xu3!r};@rSzn7bV|5MAB)rbzyjihEGMNPX)eKr?sk8I58b6l2Z#q1C(!#;i!AUAcWJp+gW*J|wdA$%?H3ZP7L?`LR"
    "(dsrZ6=uAUb4~9Ac)-_Z=lzNLB&k4S8ibvYYVTy_#OgrDj5Vemp}~g3>Glq`2B7eS^H*4Kma{EiBsnPaQndkUvX)BK1qT)w<eVSDcpNh;GYOSK"
    "VKzd$4aBa;5CIyc+<Ec47t|jXqsKEH7sT?n76yWj%r6UkdTJdA@%OT|5v_=CplNH)59v(`W08bGgJMDP@DSar+#|FykzvI3m<<2}a#49SoQS|_"
    "eh(a3nEXn?*#Th#Y}*vO-x{@C=TC*>YLvl!ulFsad167m6~ID-+&d51Jzg8;X7}!4K@kYX;BFm<mZ3K`I5oJL>%m~*>51ZSa`Ck5INIerWZjNV"
    "a(bn`Y51aAIy0m1dr`2Y39@2%2M?r7i&_DK-o;CaaxJphM>$i18=1L8&hv-t<u_9EC|w~?c-k;_zLDjKbFb<q$k)C-QpC2>YVr0MxfO8H)ta=B"
    "@KIH`fY$mN<+gPQbTgu$gx0>e=&op`nbg*ydx+J-tX;y82fE#|nh7}`>lqTP2o+ZpP;e}HevL<MjxpU5K1SYMQGzE#{K@8**+#-kyuNa6lc<!T"
    "+-;P0x03y({Aug4|3zKUTmiN2KA-{TNr&b;Jt=nKjKToEIP5?*wMCKv+W(%2z;;#SU{N8GmIoL`E3dN4xtMc8>ef2)n894EsC0HH;$wohD)Usy"
    "5seeo&p@a<UM_ZjJsY+aQh2~9lR<PV^T?~N#DE;~de4)B75(nH*-eVNV#^Z|(mZo{ap*5mUR1Pn#?nqd{32qo*MHErZLH?a4)yl@GzVjW@l%{a"
    "fAbJat!BNA(oJg1#V*AO`&Yavev#SsBSWU_lP11lQYf=So$~DOvKqo9ebH0jrSO50&AItw^w=;O@Jem3Hu$fRwQH2RXcDd;o7@ClbS`h(s0O!y"
    "eP{=T|I=TU*pKvKR9hema6s_^X!a;?0(NbD@<p?d$CUQsm6}k?WCr~Zn4`Mk!*1)FDxZ2AiWzfMobK9?J7Yz@^uTa~`VQI{X$M5K2FQ7--3BJ9"
    "A&HFhGKa}M#*R`VKFHulzG<`nHBh}uvqC^aAk%Jv(n=3J^lP<mL-8)q#^Iy-OKSd0?UrnmHgH48<<uA~&CM<<Zc|bEWXKI9J^{=MFn#iRWc>L&"
    "^^Z9+saceJCRI@a+BNPygr*%>ILf4TC*HSceCqeNBX~*es?z7yN}-}JFRG#ZXjfRIP8o`^a3Ey5CkxJD?ir@2jstmxm5qglX<2P`H8jWk*$4Z3"
    "WrGzu!>^({(QG%Sd;MVyCh$zCt&#Vo6$UU4QatGa3bJlE)0~4#zr1sGKxGBQ??~AbeknvQLf_XzEpD-R{;Ct&ahKL#BGiHDI&f??BUcGwy4oKM"
    "bEChm-T@hm>AKk!PthH~GsY6~e02NleEyJ>{Xf$h50mMDZLB9G6emKZg4vQBsSq1vDV9$_h6kE&hA?thlrBR4s9Jm&!xnKkYosp^UVX7roHtGE"
    "LbezR0XCyaZgCe;K--N;EOP+xsVt1ARgw~@DrR>SCpG68FWC&g`}E)8LgRN1nZNBt@*F|6-NWzJH61OO#~*RX*t&=H<QO9!B=gTv?s+?;Ktl}O"
    "AV~zdA|uv5oJ**IalMAZS+5Xdk@^qZpaikgJ-y5R(>Btl{Yv;`$v(TElJ7=(ZpIr%u=<m^rZE95ZFN_i->H%uqtXiOR`&K%yH*phH$ubn1Ewz="
    "FkH{2-7zl$+_5rCOy)k&1xIJ3#701qeGJ&=C6+8iX*O3;P>#jv0kl^-dFgqO@?B&HUMk!n2r(_x{w;IY&v^!2PE0uBW#z)U`3gnyh6HzxF<0!A"
    "j`iJ8OOh6<JiOr;+mf$}O#27D#Tr6_?_B;vR6-vL3B*^kmh|hfgkq;`!8FQ`c@o%RHB%ZlM>_x%gK>BBTYjP8Yv9#Zfrs0*u=?@9xjZMDNySWi"
    "^;rCdLL@c^VqehF+Mourp2?8_z_mD9i7_)VEO^1JVVjr(YeDjBpo?oa&;sZl8gZbMlP{k$Axs@^_M5vJZeV^N^|iFDf~nbR33fW;9P|h>K6I~U"
    "fsUIECf!r=6CmOSM8AN!fla%Fvx4`-Ni2o%1g=F7h4qZ4IQ7uUKJdndX?hzrN|uM*{!Pgvqw>?--~;y?C@P^CG?>gp0p?>#=6A-JS@*>lifaMD"
    ")Gz0)lMvk+00000!}JFwYBU`400FKxi0K6Y+h~hDvBYQl0ssI200dcD"
)
_CASED_TO_QWEN2 = bytes(([0, 1, 1, 1, 0, 2, 3, 4][b & 7] | (b & 0x80)) for b in range(256))


@functools.cache
def _unpack() -> tuple[bytes, bytes, int, bytes, bytes, int, bytes, int, bytes, int]:
    c_blk, n_blk, n_pairs, n_starters, sha256 = _SHAPE
    raw = lzma.decompress(base64.b85decode(_BLOB_B85))
    o1 = STAGE1_LEN
    o2 = o1 + 256 * c_blk
    o3 = o2 + STAGE1_LEN
    o4 = o3 + 256 * n_blk
    o5 = o4 + 8 * n_pairs
    if len(raw) != o5 + 4 * n_starters or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Unicode tables do not match their checksum")
    return raw[:o1], raw[o1:o2], c_blk, raw[o2:o3], raw[o3:o4], n_blk, raw[o4:o5], n_pairs, raw[o5:], n_starters


@functools.cache
def load_unicode_tables(classes: str) -> tuple[bytes, bytes, int]:
    """``(stage1, stage2, blocks)`` for ``classes`` ("cased" or "qwen2")."""
    s1, s2, blocks = _unpack()[:3]
    if classes == "cased":
        return s1, s2, blocks
    if classes == "qwen2":
        return s1, s2.translate(_CASED_TO_QWEN2), blocks
    raise KeyError(classes)


def load_nfc_check_table() -> tuple[bytes, bytes, int, bytes, int, bytes, int]:
    """``(stage1, stage2, blocks, pairs, pair_count, starters, starter_count)`` for NFC quick-check."""
    return _unpack()[3:]

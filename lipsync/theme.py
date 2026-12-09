"""Look and feel of the web app: a silent-film theatre (intertitle cards, film strip, velvet curtains)."""

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Limelight&family=Special+Elite&display=swap" rel="stylesheet">')

CSS = """
:root{--velvet:#2b0b10;--velvet-deep:#160508;--brass:#c9a24a;--brass-hi:#f0cf7a;--paper:#efe3c2;--ink:#21170a;--beam:#fff1c9;--rust:#9c2f22;--line:#5a4420}
html,body{background:#160508!important}
.gradio-container{max-width:1180px!important;margin:0 auto;font-family:'Special Elite','Courier New',monospace!important;color:var(--paper);
  background:radial-gradient(880px 460px at 50% 0,rgba(255,241,201,.22),transparent 70%),
  repeating-linear-gradient(90deg,#2b0b10 0 34px,#3a1119 34px 58px,#230a0e 58px 96px)!important}
.gradio-container::before{content:"";position:fixed;inset:-10%;z-index:0;pointer-events:none;opacity:.08;mix-blend-mode:screen;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>");
  animation:grain .9s steps(5) infinite}
.gradio-container::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;background:radial-gradient(ellipse at 50% 40%,transparent 50%,rgba(0,0,0,.6) 100%)}
.gradio-container>*{position:relative;z-index:1}
@keyframes grain{0%{transform:translate(0,0)}25%{transform:translate(-3%,2%)}50%{transform:translate(2%,-3%)}75%{transform:translate(-2%,-2%)}100%{transform:translate(0,0)}}
footer{display:none!important}
.hero{text-align:center;padding:34px 12px 10px}
.hero h1{font-family:'Limelight',serif!important;font-weight:400;font-size:clamp(48px,10vw,112px);line-height:1;margin:0;color:var(--paper);
  text-shadow:0 0 22px rgba(255,241,201,.5),0 0 70px rgba(201,162,74,.35),4px 4px 0 var(--rust)}
.hero p{margin:14px auto 0;max-width:560px;font-size:17px;line-height:1.55;color:#dccb9d}
.ptitle{font-size:18px;color:var(--brass-hi);border-bottom:1px solid var(--line);padding:2px 0 8px;margin:6px 0 12px}
.block,.form{background:rgba(22,5,8,.72)!important;border-color:var(--line)!important}
label span,.block-label{font-family:'Special Elite',monospace!important;color:var(--brass-hi)!important}
#roll{font-family:'Limelight',serif!important;font-size:22px!important;letter-spacing:.04em;color:var(--ink)!important;
  background:linear-gradient(180deg,#ffe29a,#c9892a)!important;border:0!important;box-shadow:0 0 0 2px var(--velvet-deep),0 0 0 4px var(--brass),0 12px 30px rgba(201,137,42,.35);transition:transform .12s}
#roll:hover{transform:translateY(-1px)} #roll:active{transform:translateY(1px)}
.cardwrap{padding:10px 8px 14px}
.intertitle{background:var(--paper);color:var(--ink);text-align:center;padding:34px 26px 26px;border:3px solid var(--ink);
  box-shadow:0 0 0 7px var(--paper),0 0 0 9px var(--ink),0 28px 60px rgba(0,0,0,.65);animation:flick 3.2s ease-in-out infinite}
.it-text{font-family:'Limelight',serif;font-size:clamp(26px,4.4vw,48px);line-height:1.3;margin:14px 0 12px;color:var(--ink)}
.it-text .w{display:inline-block;opacity:0;transform:translateY(10px);animation:wordin .55s ease forwards}
.it-text .dim{font-size:.5em;font-family:'Special Elite',monospace;opacity:.6}
@keyframes wordin{to{opacity:1;transform:none}}
@keyframes flick{0%,100%{filter:brightness(1)}47%{filter:brightness(.97)}50%{filter:brightness(1.04)}}
.orn{letter-spacing:.5em;font-size:15px;color:var(--rust)} .orn.sm{letter-spacing:.02em;font-size:13px;color:#5b4524;margin-top:6px}
.script{margin-top:16px;padding-top:12px;border-top:1px solid #a58d57;font-size:14px;color:#3b2c12}
.screenoff{background:#0a0405;border:3px solid var(--line);padding:56px 20px;text-align:center;
  background-image:repeating-linear-gradient(0deg,rgba(255,255,255,.03) 0 1px,transparent 1px 4px)}
.nosig{font-family:'Limelight',serif;font-size:34px;color:#4a3a1e} .screenoff p{color:#9a8658;margin:10px 0 0}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 4px;justify-content:center}
.chip{border:1px dashed #7a5d28;color:#e8d7aa;padding:4px 10px;font-size:12.5px;background:rgba(201,162,74,.08)} .chip b{color:var(--brass-hi);font-weight:400}
.script .chip{color:#3b2c12;border-color:#8b7239} .script .chip b{color:var(--rust)}
.strip{background:#0b0506;border:1px solid var(--line);overflow-x:auto;padding:2px 0}
.holes{height:10px;margin:6px 0;min-width:max-content;width:100%;background:repeating-linear-gradient(90deg,transparent 0 10px,#d8c89c 10px 22px,transparent 22px 32px);opacity:.85}
.frames{display:flex;gap:6px;padding:0 8px;width:max-content}
.frames figure{margin:0}.frames img{display:block;height:92px;border:2px solid #1c1208}
.frames figcaption{font-size:11px;color:var(--brass);text-align:center;padding:3px 0}
.tape{background:#0b0506;border:1px solid var(--line);padding:10px 8px 4px}
.tk{font-family:'Special Elite',monospace;font-size:15px;fill:var(--brass-hi)} .tn{font-size:9px;fill:#8d7338;font-family:'Special Elite',monospace}
.ledger{margin:0;padding-left:20px;color:#dccb9d;line-height:1.9} .ledger em{color:#9a8658;font-size:12px} .lt{color:var(--brass);font-size:12px}
.ledger-empty{color:#9a8658}
.foot{text-align:center;color:#a99768;font-size:13px;line-height:1.6;max-width:760px;margin:22px auto 30px}
@media (prefers-reduced-motion:reduce){.gradio-container::before,.intertitle,.it-text .w{animation:none!important;opacity:1;transform:none}}

.rawline{margin:6px 8px 0;text-align:center;font-size:13px;color:#b9a77a}
.rawline b{color:var(--brass-hi);font-weight:400}
.note{margin:8px 8px 0;text-align:center;font-size:13px;color:#e0a07a}
"""


def build_theme(gr):
    return gr.themes.Base(primary_hue=gr.themes.colors.amber, neutral_hue=gr.themes.colors.stone).set(
        body_background_fill="#160508", body_background_fill_dark="#160508",
        body_text_color="#efe3c2", body_text_color_dark="#efe3c2",
        block_background_fill="#160508", block_background_fill_dark="#160508",
        block_border_color="#5a4420", block_border_color_dark="#5a4420",
        block_label_background_fill="#2a0d12", block_label_background_fill_dark="#2a0d12",
        block_label_text_color="#f0cf7a", block_label_text_color_dark="#f0cf7a",
        input_background_fill="#0f0305", input_background_fill_dark="#0f0305",
        button_primary_background_fill="#c9892a", button_primary_background_fill_dark="#c9892a",
        button_primary_text_color="#21170a", button_primary_text_color_dark="#21170a")

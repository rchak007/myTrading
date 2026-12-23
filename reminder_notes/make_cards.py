#!/usr/bin/env python3
"""
make_cards.py
=============
Regenerates the info-note cards WE own, which ride at the end of every
reminder email:

    03-pbd-structure.png   P / b / D market structure + the breakout rule
    04-buy-cheap.png       the one discipline his own data says he breaks
    05-catch-winners.png   a pointer to the 17-step doc, so it is not lost
    06-benter-method.png   a pointer to the expected-value doc
    07-vix-regime.png      the VIX fear-gauge bands, with what the data says
    08-market-cycle.png    the four-phase Wyckoff cycle, and the tool per phase
    09-fib-sizing.png      Fibonacci as a swing-line cross-check and dip ladder
    10-fib-trim.png        the way up: fib extension trim ladder, core kept
    11-covered-calls.png   covered-call rules: delta, strike, expiry, rolls
    12-covered-calls-by-ticker.png  calm / normal / wild: delta + expiry
    13-cash-secured-puts.png        CSP rules: strike at the Fib buy level
    14-csp-by-ticker.png            CSP delta + expiry for his put names
    15-trading-flywheel.png         premium → growth → assets (ANT, SPCX)

    .venv/bin/python reminder_notes/make_cards.py

KEPT AS A SCRIPT, NOT JUST A PNG. The other two cards are screenshots of
someone else's slides and cannot be edited. This one is ours, so the source
of truth is code: change a line here and regenerate, rather than hunting for
whatever made the image.

Content is the PbD method (Tom Vorwald, via Patrick Nill) plus the breakout
rule Chakravarti asked to have rolled in. Drawn rather than written out,
because the whole point of the method is the SHAPE.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "03-pbd-structure.png"
OUT_CHEAP = HERE / "04-buy-cheap.png"
OUT_WINNERS = HERE / "05-catch-winners.png"
OUT_BENTER = HERE / "06-benter-method.png"
OUT_VIX = HERE / "07-vix-regime.png"
OUT_CYCLE = HERE / "08-market-cycle.png"
OUT_FIB = HERE / "09-fib-sizing.png"
OUT_FIB_TRIM = HERE / "10-fib-trim.png"
OUT_CC = HERE / "11-covered-calls.png"
OUT_CC_TICK = HERE / "12-covered-calls-by-ticker.png"
OUT_CSP = HERE / "13-cash-secured-puts.png"
OUT_CSP_TICK = HERE / "14-csp-by-ticker.png"
OUT_FLYWHEEL = HERE / "15-trading-flywheel.png"
W, H = 1600, 1120

BG = (13, 13, 16)
WHITE = (255, 255, 255)
MUTED = (156, 163, 175)
BLUE = (59, 130, 246)
RED = (239, 68, 68)
GREEN = (74, 222, 128)
AMBER = (250, 204, 21)
TEAL = (45, 212, 191)
VIOLET = (167, 139, 250)
LINE = (55, 55, 62)

F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font = lambda sz, bold=False: ImageFont.truetype(FB if bold else F, sz)


def shape(d, x, y, w, h, kind, colour):
    """A little price path. P rises then balances high, b falls then balances
    low, D just oscillates — the glyph IS the lesson."""
    mid, lo, hi = y + h // 2, y + h - 10, y + 10
    if kind == "P":
        d.line([(x, lo), (x + w * 0.45, hi)], fill=colour, width=7)
        d.rectangle([x + w * 0.45, hi - 6, x + w, hi + 46], outline=colour, width=4)
    elif kind == "b":
        d.line([(x, hi), (x + w * 0.45, lo)], fill=colour, width=7)
        d.rectangle([x + w * 0.45, lo - 46, x + w, lo + 6], outline=colour, width=4)
    else:                                            # D — balance, no trend
        d.rectangle([x, mid - 30, x + w, mid + 30], outline=colour, width=4)
        pts = [(x + w * f, mid + (26 if i % 2 else -26))
               for i, f in enumerate((0.08, 0.28, 0.48, 0.68, 0.9))]
        d.line(pts, fill=colour, width=5)


def main() -> Path:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    d.text((W // 2, 62), "P · b · D  —  Market Structure",
           font=font(54, True), fill=WHITE, anchor="mm")
    d.text((W // 2, 124), "strong move  →  balance  →  next opportunity",
           font=font(30), fill=MUTED, anchor="mm")

    rows = [("P", BLUE, "Strong move UP, then sideways near the top",
             "Buyers pushed it higher. Now consolidating."),
            ("b", RED, "Strong move DOWN, then sideways near the bottom",
             "Sellers pushed it lower. Now consolidating."),
            ("D", MUTED, "Back and forth inside a range",
             "Buyers and sellers balanced. No edge yet.")]
    y = 196
    for letter, colour, what, means in rows:
        d.text((96, y + 58), letter, font=font(76, True), fill=colour, anchor="mm")
        shape(d, 168, y + 8, 180, 100, letter, colour)
        d.text((400, y + 34), what, font=font(31, True), fill=WHITE)
        d.text((400, y + 78), means, font=font(27), fill=MUTED)
        y += 132

    d.line([(90, y + 14), (W - 90, y + 14)], fill=LINE, width=2)
    y += 56

    d.text((90, y), "THE BREAKOUT RULE", font=font(32, True), fill=WHITE)
    y += 58
    for colour, head, tail in (
            (GREEN, "Breaks ABOVE the range and HOLDS", "follow it up"),
            (RED, "Breaks BELOW the range and HOLDS", "follow it down"),
            (MUTED, "Stays inside", "nothing to follow yet")):
        d.text((100, y), "●", font=font(26), fill=colour)
        d.text((140, y), head, font=font(29, True), fill=WHITE)
        d.text((140 + d.textlength(head, font=font(29, True)) + 18, y),
               f"→  {tail}", font=font(29), fill=colour)
        y += 50

    y += 26
    d.rectangle([90, y, W - 90, y + 132], outline=(90, 70, 20), width=3)
    d.text((118, y + 26), "THE CRUCIAL PART IS  “AND HOLDS”",
           font=font(29, True), fill=(250, 204, 21))
    d.text((118, y + 70),
           "Price can poke outside the range and reverse — a false breakout.",
           font=font(26), fill=MUTED)
    d.text((118, y + 100),
           "Wait for a CLOSE outside, then a retest where the boundary holds.",
           font=font(26), fill=MUTED)

    # Placed relative to the box, not to H — the footer and the warning
    # overlapped the first time because one was measured from the bottom and
    # the other from the flow.
    d.text((W // 2, y + 184), "PbD method — Tom Vorwald, via Patrick Nill",
           font=font(22), fill=(90, 95, 105), anchor="mm")

    img.save(OUT, optimize=True)
    return OUT


def buy_cheap() -> Path:
    """A deliberately small tile. One instruction, one reason.

    It earns its place because it is the discipline his OWN record says he
    breaks: MU 2026 was trimmed at $379 and bought back at $444, $483, $990
    and $1,038 — in a year the stock went 3.1x, the churn still cost $3,487
    against simply holding. The level was always on the sheet.
    """
    w, h = 1600, 430
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=GREEN)

    d.text((78, 104), "BUY CHEAP !", font=font(96, True), fill=GREEN, anchor="lm")
    d.text((78, 186), "Wait for Rec_Dip. The level is already on the sheet.",
           font=font(36), fill=WHITE, anchor="lm")

    d.line([(78, 244), (w - 78, 244)], fill=LINE, width=2)
    d.text((78, 292),
           "Chasing the re-entry is what costs you — not the trim.",
           font=font(30, True), fill=(250, 204, 21), anchor="lm")
    d.text((78, 344),
           "MU 2026: trimmed at $379, bought back at $444 · $483 · $990 · $1,038.",
           font=font(27), fill=MUTED, anchor="lm")
    d.text((78, 386),
           "The stock went 3.1x that year and the churn still cost $3,487.",
           font=font(27), fill=MUTED, anchor="lm")

    img.save(OUT_CHEAP, optimize=True)
    return OUT_CHEAP


def catch_winners() -> Path:
    """A POINTER, not a summary. Chakravarti's reason, 2026-10-12: *"so it
    keeps me not losing track of it."*

    A 17-step framework does not fit on a tile and should not be squeezed onto
    one — the doc exists for that. So the tile carries three things: the name
    of the file, where it lives, and the one line the whole framework
    compresses to. Enough to recognise it and go read it.

    It is last of the five on purpose. The cards above are things to DO while
    the market is open; this is homework for before you buy a new name.
    """
    w, h = 1600, 470
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=TEAL)

    d.text((78, 96), "CATCH WINNERS EARLY", font=font(76, True), fill=TEAL,
           anchor="lm")
    d.text((78, 168), "See the doc before sizing into a NEW name.",
           font=font(36), fill=WHITE, anchor="lm")

    d.text((78, 232), "HOW-TO-CATCH-WINNING-STOCK.md", font=font(38, True),
           fill=AMBER, anchor="lm")
    d.text((78, 278), "in   myTrading / Documentation / research", font=font(27),
           fill=MUTED, anchor="lm")

    d.line([(78, 322), (w - 78, 322)], fill=LINE, width=2)
    d.text((78, 368),
           "space → leader → financials → moat → entry/exit",
           font=font(34, True), fill=WHITE, anchor="lm")
    d.text((78, 424),
           "17 steps · InvestAnswers, + book-to-bill.   "
           "Know the exit before the entry.",
           font=font(26), fill=MUTED, anchor="lm")

    img.save(OUT_WINNERS, optimize=True)
    return OUT_WINNERS


def benter() -> Path:
    """A POINTER, like 05. The method in one line, and where the doc lives.

    It pairs with catch-winners rather than repeating it: that one asks
    whether the business is good and early, this one whether the price is low
    enough relative to what it is worth. A name can pass one and fail the
    other — the doc's own AAPL example is exactly that.
    """
    w, h = 1600, 500
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=VIOLET)

    d.text((78, 96), "BENTER METHOD", font=font(76, True), fill=VIOLET,
           anchor="lm")
    d.text((78, 168), "Is the PRICE low enough for what it is worth?",
           font=font(36), fill=WHITE, anchor="lm")

    d.text((78, 232), "BENTER-METHOD.md", font=font(38, True), fill=AMBER,
           anchor="lm")
    d.text((78, 278), "in   myTrading / Documentation / research", font=font(27),
           fill=MUTED, anchor="lm")

    d.line([(78, 318), (w - 78, 318)], fill=LINE, width=2)
    d.text((78, 360),
           "Don't pick winners — find where YOUR probability beats the price.",
           font=font(31, True), fill=WHITE, anchor="lm")
    # The scoring scale is on the tile because it is the bit that gets
    # skipped: an analysis without a number can hedge forever.
    # MEASURED, not a guessed offset. A fixed 452px put the scale on top of
    # the label the first time — textlength is the only way to know.
    lead, lf = "End every one with a SCORE /10", font(29, True)
    d.text((78, 410), lead, font=lf, fill=AMBER, anchor="lm")
    d.text((78 + d.textlength(lead, font=lf) + 26, 410),
           "10 clean buy  ·  5 neutral  ·  0 don't buy",
           font=font(27), fill=WHITE, anchor="lm")
    d.text((78, 450),
           "Pay for uncertainty: a big gap on an unproven thesis is not a big "
           "score.",
           font=font(25), fill=MUTED, anchor="lm")

    img.save(OUT_BENTER, optimize=True)
    return OUT_BENTER


def market_cycle() -> Path:
    """The Wyckoff four-phase cycle, from three Smart Money Decode X slides
    Chakravarti sent on 2026-10-24.

    THREE SCREENSHOTS, ONE IDEA — so one card. The slides were: a BTC chart
    with the four phases marked; "THE HEARTBEAT — REPEATING ENDLESSLY" showing
    the same shape across 2018-2024; and a wheel captioned "EVERY CONCEPT = A
    TOOL FOR THIS CYCLE" assigning one tool to each phase. Pasted as three
    images they would be three-quarters redundant, and the email already runs
    seven cards.

    THE REASON IT EARNS A SLOT is the last line, which is ours rather than
    theirs: his Structure column already names the phase. BULL+BULLISH is
    markup, BEAR+BEARISH is markdown, and MIXED is the honest answer during
    the two phases where nobody can tell accumulation from distribution until
    afterwards. A framework that maps onto a column he already reads every
    morning is worth more than one that needs new tooling.
    """
    w, h = 1600, 860
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=VIOLET)

    # 58px ran off the right edge and clipped the final letter. Measured
    # rather than guessed: the string is long, so the size follows from it.
    d.text((78, 76), "THE MARKET CYCLE  —  REPEATING ENDLESSLY",
           font=font(48, True), fill=VIOLET, anchor="lm")
    d.text((78, 134),
           "Four phases, always the same order. Every tool you own is a tool "
           "for ONE of them.",
           font=font(31), fill=WHITE, anchor="lm")

    QUIET = (148, 163, 184)
    # The glyph IS the lesson, as with the P/b/D card: flat, up, chop, down.
    paths = [
        (QUIET, [(100, 405), (155, 388), (210, 412), (265, 390), (320, 410),
                 (375, 387), (430, 402), (470, 386)]),
        (GREEN, [(470, 386), (530, 332), (572, 356), (648, 272), (696, 296),
                 (768, 236), (810, 226)]),
        (AMBER, [(810, 226), (852, 203), (894, 247), (942, 208), (990, 252),
                 (1038, 212), (1086, 256), (1128, 218), (1170, 246)]),
        (RED,   [(1170, 246), (1228, 302), (1270, 282), (1340, 356),
                 (1382, 340), (1452, 396), (1500, 412)]),
    ]
    for colour, pts in paths:
        d.line(pts, fill=colour, width=7, joint="curve")

    for x in (470, 810, 1170):
        for y in range(190, 440, 16):
            d.line([(x, y), (x, y + 8)], fill=LINE, width=2)

    phases = [("ACCUMULATION", "sideways, quiet", 100, 470, QUIET),
              ("MARKUP", "the uptrend", 470, 810, GREEN),
              ("DISTRIBUTION", "choppy, toppy", 810, 1170, AMBER),
              ("MARKDOWN", "the downtrend", 1170, 1500, RED)]
    for name, sub, x0, x1, colour in phases:
        cx = (x0 + x1) // 2
        d.text((cx, 476), name, font=font(31, True), fill=colour, anchor="mm")
        d.text((cx, 512), sub, font=font(24), fill=MUTED, anchor="mm")

    d.line([(78, 556), (w - 78, 556)], fill=LINE, width=2)
    d.text((78, 598), "EVERY CONCEPT IS A TOOL FOR ONE PHASE",
           font=font(30, True), fill=AMBER, anchor="lm")

    tools = [("ACCUMULATION", "Volume analysis", QUIET),
             ("MARKUP", "Liquidity sweeps", GREEN),
             ("DISTRIBUTION", "Order blocks", AMBER),
             ("MARKDOWN", "Market structure", RED)]
    x = 78
    for name, tool, colour in tools:
        # Taller box and both lines anchored to their MIDDLE, so a descender
        # cannot drop through the border the way "Volume analysis" did.
        d.rectangle([x, 630, x + 348, 734], outline=colour, width=3)
        d.text((x + 20, 662), name, font=font(25, True), fill=colour,
               anchor="lm")
        d.text((x + 20, 703), tool, font=font(25), fill=WHITE, anchor="lm")
        x += 362

    d.text((78, 772),
           "YOUR SHEET ALREADY NAMES THE PHASE —  Structure: BULLISH = "
           "markup  ·  BEARISH = markdown",
           font=font(26, True), fill=TEAL, anchor="lm")
    d.text((78, 814),
           "MIXED is the honest answer in the other two: nobody separates "
           "accumulation from distribution until afterwards.",
           font=font(24), fill=MUTED, anchor="lm")

    img.save(OUT_CYCLE, optimize=True)
    return OUT_CYCLE


def vix_regime() -> Path:
    """The VIX bands, from Justin Banks (@RealJGBanks) 2026-10-17, plus what
    ten years of data actually says about them.

    Chakravarti asked for it knowing it cuts against the rest of the book:
    *"I know this contradicts our philosophy"*. It does, in one direction
    only, and the card says which — a tile that printed "TRIM below 20"
    unqualified would be advice to sell for 69% of all trading days.

    Checked over 10 years to 2026-10-16, SPY forward 60 days:

        > 40   +19.6%  (100% of the time, but only ~4 real episodes)
        30-40  + 7.0%
        20-30  + 4.2%
        < 20   + 2.4%  on 69% of all days — still positive

    So the BUY half is real and the TRIM half is not, and both belong on the
    card. The buy side is also the half that contradicts our stops: at VIX 40
    a close-confirmed stop has already sold.
    """
    w, h = 1600, 560
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=RED)

    d.text((78, 82), "VIX  —  THE FEAR GAUGE", font=font(66, True), fill=RED,
           anchor="lm")
    d.text((78, 144), "Wall Street's fear gauge. Market-wide, not per-ticker.",
           font=font(32), fill=WHITE, anchor="lm")

    bands = [("> 40", "BUY THE PANIC", RED),
             ("30 - 40", "START BUYING", (251, 146, 60)),
             ("20 - 30", "HOLD POSITIONS", (148, 163, 184)),
             ("< 20", "TRIM / REDUCE RISK", GREEN)]
    x = 78
    for lvl, what, colour in bands:
        d.rectangle([x, 196, x + 348, 286], outline=colour, width=3)
        d.text((x + 20, 226), lvl, font=font(34, True), fill=colour)
        d.text((x + 20, 262), what, font=font(23), fill=WHITE)
        x += 362

    d.line([(78, 322), (w - 78, 322)], fill=LINE, width=2)
    d.text((78, 364), "10 YEARS OF DATA — SPY, 60 days forward:",
           font=font(29, True), fill=AMBER, anchor="lm")
    d.text((78, 410),
           "VIX > 40  →  +19.6%, every time.   30-40  →  +7.0%.   "
           "The BUY half is real.",
           font=font(27), fill=WHITE, anchor="lm")
    d.text((78, 452),
           "But VIX < 20 is 69% of ALL days and still +2.4% — that is not a "
           "sell signal.",
           font=font(27), fill=(252, 165, 165), anchor="lm")
    d.text((78, 506),
           "Market-wide overlay, not a stock picker. At VIX 40 a "
           "close-confirmed stop has already sold.",
           font=font(24), fill=MUTED, anchor="lm")

    img.save(OUT_VIX, optimize=True)
    return OUT_VIX


def fib_sizing() -> Path:
    """Fibonacci as a CROSS-CHECK on his own swing lines and as a SIZING map,
    from the MU discussion of 2026-11-21. Not a new signal.

    His words: "I could also use the fib just to check myself" and "the fib
    gives me a little better idea for sizing point of view". The swing lines
    say WHERE price may turn; only the fib turns the whole move into 0-100%,
    so the dip cash can be split before the drop starts.

    The MU line is on the card for the same reason the MU numbers are on
    BUY CHEAP: anchored at the 652 swing low, the ladder ran out of cash at
    652; anchored at the 312 base of the last big correction, cash was still
    left at 594. Anchor choice is art; the sizing rule is what protects.
    """
    w, h = 1600, 900
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=AMBER)

    d.text((78, 76), "FIBONACCI  —  SIZE THE DIP", font=font(62, True),
           fill=AMBER, anchor="lm")
    d.text((78, 136),
           "A cross-check on your swing lines, and a map for HOW MUCH to buy "
           "at each depth.",
           font=font(30), fill=WHITE, anchor="lm")

    d.line([(78, 180), (w - 78, 180)], fill=LINE, width=2)
    d.text((78, 220), "ANCHOR", font=font(30, True), fill=AMBER, anchor="lm")
    d.text((250, 220),
           "Meaningful swing low → the high. The base of the last BIG, long "
           "correction,",
           font=font(27), fill=WHITE, anchor="lm")
    d.text((250, 258),
           "not a one- or two-week dip. It is an art — nobody knows which "
           "fib will hold.",
           font=font(27), fill=MUTED, anchor="lm")

    # The ladder: one box per level, deeper = bigger tranche.
    d.text((78, 320), "LADDER  (% of the cash planned for THIS name)",
           font=font(30, True), fill=AMBER, anchor="lm")
    steps = [("0.382", "10%", (148, 163, 184)),
             ("0.5", "15%", TEAL),
             ("0.618", "25%", GREEN),
             ("0.786", "25%", (251, 146, 60)),
             ("1.0", "25%  if business OK", RED)]
    x = 78
    for lvl, pct, colour in steps:
        d.rectangle([x, 356, x + 274, 454], outline=colour, width=3)
        d.text((x + 18, 386), lvl, font=font(32, True), fill=colour,
               anchor="lm")
        d.text((x + 18, 428), pct, font=font(24), fill=WHITE, anchor="lm")
        x += 290

    d.line([(78, 494), (w - 78, 494)], fill=LINE, width=2)
    d.text((78, 534), "CONFLUENCE", font=font(30, True), fill=AMBER,
           anchor="lm")
    d.text((330, 534),
           "Draw 2-3 fibs. Put the bigger buys where they agree with each "
           "other",
           font=font(27), fill=WHITE, anchor="lm")
    d.text((330, 572),
           "and with your own swing lines. If they disagree, trust your lines.",
           font=font(27), fill=MUTED, anchor="lm")

    d.rectangle([78, 616, w - 78, 758], outline=(120, 40, 40), width=3)
    d.text((106, 652), "1.0 IS NOT A FLOOR", font=font(30, True), fill=RED,
           anchor="lm")
    d.text((106, 694),
           "A full retracement means that fib FAILED. Redraw, re-check the "
           "business —",
           font=font(26), fill=WHITE, anchor="lm")
    d.text((106, 726),
           "never put most of the cash on a short-swing fib's 1.0.",
           font=font(26), fill=WHITE, anchor="lm")

    d.text((78, 802),
           "MU 2026:  anchored at the 652 swing low, the ladder was spent by "
           "652.",
           font=font(26), fill=(252, 165, 165), anchor="lm")
    d.text((78, 842),
           "Anchored at the 312 base (-34% correction), cash was still left "
           "at 594.",
           font=font(26), fill=MUTED, anchor="lm")

    img.save(OUT_FIB, optimize=True)
    return OUT_FIB


def fib_trim() -> Path:
    """The way UP, companion to 09. Trend-based fib EXTENSION for trims.

    The warning line is his own backtest (2026-11-21, 33 names, 3 years):
    unfiltered band trims in uptrends cost a median ~18 pts vs holding. So
    the card keeps trims small, from the higher extensions only, and out of
    a non-core slice — and points back at BUY CHEAP for the re-entry.
    """
    w, h = 1600, 880
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=GREEN)

    d.text((78, 76), "FIBONACCI  —  TRIM THE RIP", font=font(62, True),
           fill=GREEN, anchor="lm")
    d.text((78, 136),
           "The way up: Trend-Based Fib EXTENSION. Trim a slice, never the core.",
           font=font(30), fill=WHITE, anchor="lm")

    d.line([(78, 180), (w - 78, 180)], fill=LINE, width=2)
    d.text((78, 220), "DRAW", font=font(30, True), fill=GREEN, anchor="lm")
    d.text((210, 220),
           "3 clicks:   A = swing low   →   B = swing high   →   "
           "C = the pullback low",
           font=font(27), fill=WHITE, anchor="lm")
    d.text((210, 258),
           "Projects the A→B move up from C. On the bounce, the old "
           "retracement levels are pauses, not sells.",
           font=font(25), fill=MUTED, anchor="lm")

    d.text((78, 320), "TRIM LADDER  (only from the non-core part)",
           font=font(30, True), fill=GREEN, anchor="lm")
    steps = [("CORE", "50-60%  never sold", TEAL),
             ("1.272", "trim 10%", (148, 163, 184)),
             ("1.618", "trim 15%", AMBER),
             ("2.0", "trim 10%", (251, 146, 60)),
             ("2.618", "trim 15%", RED)]
    x = 78
    for lvl, pct, colour in steps:
        d.rectangle([x, 356, x + 274, 454], outline=colour, width=3)
        d.text((x + 18, 386), lvl, font=font(32, True), fill=colour,
               anchor="lm")
        d.text((x + 18, 428), pct, font=font(24), fill=WHITE, anchor="lm")
        x += 290

    d.line([(78, 494), (w - 78, 494)], fill=LINE, width=2)
    d.text((78, 534), "BEFORE YOU TRIM", font=font(30, True), fill=GREEN,
           anchor="lm")
    d.text((424, 534),
           "Know where you would buy it back — a retracement",
           font=font(27), fill=WHITE, anchor="lm")
    d.text((424, 572),
           "of the new leg. Chasing the re-entry is what costs (BUY CHEAP).",
           font=font(27), fill=MUTED, anchor="lm")

    d.rectangle([78, 616, w - 78, 758], outline=(90, 70, 20), width=3)
    d.text((106, 652), "YOUR OWN BACKTEST", font=font(30, True), fill=AMBER,
           anchor="lm")
    d.text((106, 694),
           "Mechanical trims in uptrends cost a median ~18 pts vs holding "
           "(33 names, 3 yrs).",
           font=font(26), fill=WHITE, anchor="lm")
    d.text((106, 730),
           "So: small slices, higher extensions only, core untouched.",
           font=font(26), fill=WHITE, anchor="lm")

    d.text((78, 802),
           "MU, if 594 holds  (A 312 · B 1,255 · C 594):",
           font=font(26, True), fill=(134, 239, 172), anchor="lm")
    d.text((78, 842),
           "1.0 ≈ 1,537   ·   1.272 ≈ 1,793   ·   1.618 ≈ 2,120   ·   "
           "2.618 ≈ 3,063",
           font=font(26), fill=MUTED, anchor="lm")

    img.save(OUT_FIB_TRIM, optimize=True)
    return OUT_FIB_TRIM


def covered_calls() -> Path:
    """Covered-call rules, agreed 2026-11-28 after a ChatGPT thread on 0.15
    delta weeklies. The additions over that thread are the ones that cost
    money when skipped: strike above the Fib trim level / old high / cost,
    skip deep red days rather than just shrinking delta, and let shares go
    on a gap instead of paying a big debit to roll.
    """
    w, h = 1600, 1040
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=VIOLET)

    d.text((78, 76), "COVERED CALLS  —  THE RULES", font=font(62, True),
           fill=VIOLET, anchor="lm")
    d.text((78, 136),
           "Stock gains first, premium second. The premium is a bonus.",
           font=font(30), fill=WHITE, anchor="lm")
    d.line([(78, 180), (w - 78, 180)], fill=LINE, width=2)

    rows = [
        ("WHICH SHARES", "Non-core only — the slice the trim ladder may sell.",
         "Only shares you are HAPPY to sell at that strike. Core: never."),
        ("WHEN", "After a green day / rally.  Deep red day = SKIP.",
         "Never past EARNINGS.  Tiny premium or strike too low = skip the week."),
        ("STRIKE", "Delta 0.15 max  (0.10-0.12 on a soft day).",
         "ABOVE all of: cost basis · old high · next Fib TRIM level (1.272)."),
        ("EXPIRY", "Stocks (NVDA · GOOG · TSLA):  7-14 days.",
         "SPY:  14-30 days — weekly SPY premium is too thin to bother."),
        ("MANAGE", "Close at 90% captured.  Just above strike near expiry:",
         "roll up & out for a credit.  GAPPED far past: let them go."),
    ]
    y = 226
    for label, line1, line2 in rows:
        d.text((78, y), label, font=font(30, True), fill=VIOLET, anchor="lm")
        d.text((424, y), line1, font=font(27), fill=WHITE, anchor="lm")
        d.text((424, y + 38), line2, font=font(25), fill=MUTED, anchor="lm")
        y += 112

    d.rectangle([78, 800, w - 78, 960], outline=(90, 70, 20), width=3)
    d.text((106, 836), "EXPECT", font=font(30, True), fill=AMBER, anchor="lm")
    d.text((106, 878),
           "0.15 delta weekly ≈ 8 weeks a year end in the money. Normal, "
           "not failure.",
           font=font(26), fill=WHITE, anchor="lm")
    d.text((106, 916),
           "Rolling a gap costs the move above the strike, not 'a little "
           "premium'.",
           font=font(26), fill=WHITE, anchor="lm")

    d.text((78, 1000),
           "Shares called away = your trim happened at a price you chose. "
           "Re-enter via CSPs or the Fib dip ladder.",
           font=font(24), fill=(196, 181, 253), anchor="lm")

    img.save(OUT_CC, optimize=True)
    return OUT_CC


def covered_calls_by_ticker() -> Path:
    """Companion to 11: the same rules, with delta and expiry set by how
    wild the ticker is. Groups from one year of daily prices, 2026-11-28
    (Documentation/research/COVERED-CALLS-BY-TICKER.md has the numbers)."""
    w, h = 1600, 900
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=VIOLET)

    d.text((78, 76), "COVERED CALLS  —  BY TICKER", font=font(62, True),
           fill=VIOLET, anchor="lm")
    d.text((78, 136),
           "Card 11 rules for all. Only delta and expiry change with how wild it is.",
           font=font(30), fill=WHITE, anchor="lm")
    d.line([(78, 180), (w - 78, 180)], fill=LINE, width=2)

    cols = [(78, "GROUP"), (360, "TICKERS"), (920, "MAX DELTA"),
            (1180, "EXPIRY")]
    for x, t in cols:
        d.text((x, 222), t, font=font(26, True), fill=MUTED, anchor="lm")

    groups = [
        ("CALM", TEAL, "SPY", "0.15-0.20", "14-30 days",
         "vol ~15-20% · no 8% days · weeklies too thin"),
        ("NORMAL", AMBER, "GOOG · IBIT · TSLA", "0.15", "7-14 days",
         "TSLA 0.12-0.15 · IBIT/BTC gaps over weekends"),
        ("WILD", RED, "MSTR · SNDK · CBRS · CRWV", "0.10", "7 days max",
         "+ SPCX · ANT (new IPOs) · gap past = let go"),
    ]
    y = 300
    for name, colour, tick, delta, exp, note in groups:
        d.rectangle([78, y - 44, w - 78, y + 96], outline=colour, width=3)
        d.text((106, y), name, font=font(34, True), fill=colour, anchor="lm")
        d.text((360, y), tick, font=font(30, True), fill=WHITE, anchor="lm")
        d.text((920, y), delta, font=font(34, True), fill=colour, anchor="lm")
        d.text((1180, y), exp, font=font(30, True), fill=WHITE, anchor="lm")
        d.text((360, y + 52), note, font=font(25), fill=MUTED, anchor="lm")
        y += 168

    d.text((78, 812),
           "Earnings: TSLA Jan 27 · GOOG Feb 3 · MSTR Feb 4 · SNDK Feb 15 · "
           "CBRS / CRWV: check each time",
           font=font(25), fill=(196, 181, 253), anchor="lm")
    d.text((78, 856),
           "TSLA delivery days and BTC weekends count like earnings.",
           font=font(25), fill=MUTED, anchor="lm")

    img.save(OUT_CC_TICK, optimize=True)
    return OUT_CC_TICK


def cash_secured_puts() -> Path:
    """The mirror of 11. A CSP is a limit BUY that pays you to wait, so the
    strike comes from the Fib dip ladder and the contract count from its
    tranche size — not from how much cash happens to be idle."""
    w, h = 1600, 1040
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=TEAL)

    d.text((78, 76), "CASH-SECURED PUTS  —  THE RULES", font=font(58, True),
           fill=TEAL, anchor="lm")
    d.text((78, 136),
           "A paid limit order. Only sell a put where you WANT to buy.",
           font=font(30), fill=WHITE, anchor="lm")
    d.line([(78, 180), (w - 78, 180)], fill=LINE, width=2)

    rows = [
        ("WHICH STOCKS", "Only names you'd happily own MORE of at that strike.",
         "Full cash set aside (strike × 100). No margin. Business check first."),
        ("WHEN", "After a red day / dip — that's when puts pay most.",
         "Never across EARNINGS.  Structure broken / falling knife = skip."),
        ("STRIKE", "AT or BELOW the next Fib BUY level (0.5 / 0.618) or support.",
         "Never above where you'd add anyway.  Your real cost = strike − premium."),
        ("SIZE", "Contracts = the Fib ladder tranche, not all your cash.",
         "One put = one rung. Keep powder for the deeper rungs (0.786, 1.0)."),
        ("MANAGE", "Close at 80-90% captured.  Assigned? Good — that's the buy.",
         "Don't roll down for a debit.  Gapped far below = thesis check."),
    ]
    y = 226
    for label, line1, line2 in rows:
        d.text((78, y), label, font=font(30, True), fill=TEAL, anchor="lm")
        d.text((424, y), line1, font=font(27), fill=WHITE, anchor="lm")
        d.text((424, y + 38), line2, font=font(25), fill=MUTED, anchor="lm")
        y += 112

    d.rectangle([78, 800, w - 78, 960], outline=(90, 70, 20), width=3)
    d.text((106, 836), "EXPECT", font=font(30, True), fill=AMBER, anchor="lm")
    d.text((106, 878),
           "Same downside as owning the stock (minus the premium). Upside = "
           "the premium only.",
           font=font(26), fill=WHITE, anchor="lm")
    d.text((106, 916),
           "In a crash you are assigned at the strike, far above the price. "
           "1.0 is not a floor.",
           font=font(26), fill=WHITE, anchor="lm")

    d.text((78, 1000),
           "Assigned shares → sell covered calls above your cost (card 11). "
           "That loop is 'the wheel'.",
           font=font(24), fill=(153, 246, 228), anchor="lm")

    img.save(OUT_CSP, optimize=True)
    return OUT_CSP


def cash_secured_puts_by_ticker() -> Path:
    """Companion to 13, for the names he sells puts on. Groups from one year
    of daily prices, 2026-11-30 (Documentation/research/CSP-BY-TICKER.md)."""
    w, h = 1600, 900
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=TEAL)

    d.text((78, 76), "CASH-SECURED PUTS  —  BY TICKER", font=font(58, True),
           fill=TEAL, anchor="lm")
    d.text((78, 136),
           "Card 13 rules for all. Only delta and expiry change with how wild it is.",
           font=font(30), fill=WHITE, anchor="lm")
    d.line([(78, 180), (w - 78, 180)], fill=LINE, width=2)

    for x, t in [(78, "GROUP"), (360, "TICKERS"), (920, "MAX DELTA"),
                 (1180, "EXPIRY")]:
        d.text((x, 222), t, font=font(26, True), fill=MUTED, anchor="lm")

    groups = [
        ("NORMAL", AMBER, "NVDA", "0.20-0.25", "7-14 days",
         "~$15k cash per put · only 4 days >8% a year"),
        ("WILD", RED, "MRVL · SKHY · SPCX", "0.15", "7 days max",
         "12-30 days a year move >8% · ~$13-14k cash per put"),
        ("NEW IPO", VIOLET, "ANT", "0.10", "7 days max",
         "1 week of history · 1 put at most until a base forms"),
    ]
    y = 300
    for name, colour, tick, delta, exp, note in groups:
        d.rectangle([78, y - 44, w - 78, y + 96], outline=colour, width=3)
        d.text((106, y), name, font=font(34, True), fill=colour, anchor="lm")
        d.text((360, y), tick, font=font(30, True), fill=WHITE, anchor="lm")
        d.text((920, y), delta, font=font(34, True), fill=colour, anchor="lm")
        d.text((1180, y), exp, font=font(30, True), fill=WHITE, anchor="lm")
        d.text((360, y + 52), note, font=font(25), fill=MUTED, anchor="lm")
        y += 168

    d.text((78, 812),
           "Earnings: MRVL Dec 1 · SKHY Jan 27 · SPCX Feb 9 · NVDA late Feb · "
           "ANT: check each time",
           font=font(25), fill=(153, 246, 228), anchor="lm")
    d.text((78, 856),
           "New IPOs (SPCX, ANT): never across the lock-up expiry either.",
           font=font(25), fill=MUTED, anchor="lm")

    img.save(OUT_CSP_TICK, optimize=True)
    return OUT_CSP_TICK


def flywheel() -> Path:
    """The trading flywheel (a course slide, "Episode 2: A Trading Flywheel"),
    redrawn with his own wheel in it, 2026-12-08: *"I do some covered calls
    and secured puts, gather the premium, and getting it accumulate into
    Anthropic or SpaceX."* Drawn rather than pasted so the circles name what
    HE does in each, not the slide's generic labels.
    """
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, h], fill=AMBER)

    d.text((78, 76), "SATY TRADING FLYWHEEL", font=font(62, True),
           fill=AMBER, anchor="lm")
    d.text((78, 136),
           "Premium is fuel, not the goal. Every cycle moves money to the right.",
           font=font(30), fill=WHITE, anchor="lm")
    d.line([(78, 180), (w - 78, 180)], fill=LINE, width=2)

    r, cy = 190, 520
    circles = [
        (300, "CASH", TEAL, ["Covered calls", "Cash-secured puts", "(+ day trades)"]),
        (800, "GROWTH", VIOLET, ["Swing trades", "Position trades", "Fib dip ladder"]),
        (1300, "ASSETS", GREEN, ["ANT · SPCX", "Core holdings", "Savings"]),
    ]
    for cx, name, colour, lines in circles:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=6)
        d.text((cx, cy - 78), name, font=font(40, True), fill=colour, anchor="mm")
        for i, t in enumerate(lines):
            d.text((cx, cy - 8 + i * 44), t, font=font(28), fill=WHITE,
                   anchor="mm")

    def arrow(x1, x2, y, colour, label, up):
        d.line([(x1, y), (x2, y)], fill=colour, width=5)
        tip = x2 if x2 > x1 else x2
        s = 1 if x2 > x1 else -1
        d.polygon([(tip, y), (tip - s * 22, y - 13), (tip - s * 22, y + 13)],
                  fill=colour)
        d.text(((x1 + x2) / 2, y + (-34 if up else 34)), label,
               font=font(24, True), fill=colour, anchor="mm")

    # Forward flow along the bottom, under the circles.
    arrow(300, 780, cy + r + 52, TEAL, "premium flows to growth", up=False)
    arrow(800, 1280, cy + r + 112, VIOLET, "gains flow to assets", up=False)
    # Rebalance goes back the other way, over the top.
    arrow(1300, 320, cy - r - 40, MUTED, "rebalance as net worth grows", up=True)

    d.text((78, 920),
           "Your wheel today: CC + CSP premium → buy ANT / SPCX. Don't let "
           "premium sit idle in Cash.",
           font=font(25), fill=(253, 230, 138), anchor="lm")

    img.save(OUT_FLYWHEEL, optimize=True)
    return OUT_FLYWHEEL


if __name__ == "__main__":
    for p in (main(), buy_cheap(), catch_winners(), benter(), vix_regime(),
              market_cycle(), fib_sizing(), fib_trim(), covered_calls(),
              covered_calls_by_ticker(), cash_secured_puts(),
              cash_secured_puts_by_ticker(), flywheel()):
        print(f"wrote {p.name:<24} ({p.stat().st_size/1024:.0f} KB)")

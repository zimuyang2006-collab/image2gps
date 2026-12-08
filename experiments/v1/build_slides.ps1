# Builds report/slides/Image2GPS_slides.pptx from v1/slides_content.json with PowerPoint (COM), and exports one PNG per
# slide to report/slides/png/ for checking. Figures come from report/figures/ (v1/report_figures_v2.py, report_fig_examples.py).
# Style: paper-like. All slide text Times New Roman, black, opaque; no bullets (short paragraphs with run-in heads);
# tables as three-line (booktabs) tables; charts placed at ONE common scale so the figure font (Arial 8 pt at print
# size) has the same size on every slide.  Inline markup in the JSON: <b>bold</b>, <i>italic</i>, <sub>subscript</sub>, <sup>superscript</sup>.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File v1\build_slides.ps1
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$spec = Get-Content -Raw -Encoding UTF8 (Join-Path $root "v1\slides_content.json") | ConvertFrom-Json
$outDir = Join-Path $root "report\slides"; $pngDir = Join-Path $outDir "png"
New-Item -ItemType Directory -Force $pngDir | Out-Null
Get-ChildItem $pngDir -Filter *.png | Remove-Item -Force

$FONT = "Times New Roman"; $BLACK = 0
$FIG_DPI = 300; $FIG_SCALE = 1.75          # slide points per printed point for every chart
function Col([string]$hex) {   # PowerPoint wants BGR
    $r = [Convert]::ToInt32($hex.Substring(0, 2), 16); $g = [Convert]::ToInt32($hex.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($hex.Substring(4, 2), 16); return $r + 256 * $g + 65536 * $b
}
function Parse-Rich([string]$text) {       # strips <b>/<i>, returns plain text + format runs (0-based start, length)
    $text = [regex]::Replace($text, '(\d) (m|s|px|min|in)(?=\W|$)', ('$1' + [char]0x00A0 + '$2'))   # keep "11.35 m" together
    $sb = New-Object System.Text.StringBuilder; $runs = @(); $open = @{}; $pos = 0
    foreach ($m in [regex]::Matches($text, '<(/?)(b|i|sub|sup)>')) {
        [void]$sb.Append($text.Substring($pos, $m.Index - $pos)); $pos = $m.Index + $m.Length
        if ($m.Groups[1].Value -eq "") { $open[$m.Groups[2].Value] = $sb.Length }
        else { $st = $open[$m.Groups[2].Value]; $runs += , @($m.Groups[2].Value, $st, ($sb.Length - $st)) }
    }
    [void]$sb.Append($text.Substring($pos))
    return @{ text = $sb.ToString().Replace("`n", "`r"); runs = $runs }
}
function Set-Rich($tr, [string]$text, $size, [bool]$bold = $false, $align = 1) {
    $p = Parse-Rich $text
    $tr.Text = $p.text
    $tr.Font.Name = $FONT; $tr.Font.Size = [single]$size; $tr.Font.Bold = [int]$bold; $tr.Font.Italic = 0
    $tr.Font.Color.RGB = $BLACK; $tr.ParagraphFormat.Alignment = $align
    foreach ($r in $p.runs) {
        if ($r[2] -le 0) { continue }
        $c = $tr.Characters($r[1] + 1, $r[2])
        switch ($r[0]) { "b" { $c.Font.Bold = -1 } "i" { $c.Font.Italic = -1 } "sub" { $c.Font.Subscript = -1 } "sup" { $c.Font.Superscript = -1 } }
    }
}
function Add-Text($s, $x, $y, $w, $h, [string]$text, $size, [bool]$bold = $false, $align = 1) {
    $tb = $s.Shapes.AddTextbox(1, [single]$x, [single]$y, [single]$w, [single]$h)
    $tf = $tb.TextFrame; $tf.WordWrap = -1; $tf.AutoSize = 0
    $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
    Set-Rich $tf.TextRange $text $size $bold $align
    return $tb
}
function Add-Paras($s, $e) {               # short paragraphs, optional hanging indent (references)
    $tb = Add-Text $s $e.x $e.y $e.w $e.h ([string]::Join("`n", $e.items)) $e.size
    $tr = $tb.TextFrame.TextRange
    $tr.ParagraphFormat.SpaceAfter = [single]$(if ($e.space) { $e.space } else { 7 })
    $tr.ParagraphFormat.Bullet.Visible = 0
    if ($e.hang) { $tb.TextFrame.Ruler.Levels(1).FirstMargin = 0; $tb.TextFrame.Ruler.Levels(1).LeftMargin = [single]$e.hang }
}
function Add-Img($s, $e) {
    $path = Join-Path $root $e.src
    $im = [System.Drawing.Image]::FromFile($path); $iw = $im.Width; $ih = $im.Height; $im.Dispose()
    if ($e.scale) {                           # common scale: printed size x FIG_SCALE, centred in the slot width
        $w = $iw / $FIG_DPI * 72 * $FIG_SCALE; $h = $ih / $FIG_DPI * 72 * $FIG_SCALE
        $x = $e.x + ($e.w - $w) / 2; $y = $e.y
    } else {
        $k = [Math]::Min($e.w / $iw, $e.h / $ih); $w = $iw * $k; $h = $ih * $k
        $x = $e.x + ($e.w - $w) / 2; $y = $e.y + ($e.h - $h) / 2
    }
    $null = $s.Shapes.AddPicture($path, 0, -1, [single]$x, [single]$y, [single]$w, [single]$h)
    Write-Output ("    img {0}: {1:N0} x {2:N0} pt at ({3:N0}, {4:N0}), bottom {5:N0}" -f (Split-Path $e.src -Leaf), $w, $h, $x, $y, ($y + $h))
}
function Set-Rule($cell, $side, $weight) {
    $b = $cell.Borders($side); $b.Visible = -1; $b.ForeColor.RGB = $BLACK; $b.Weight = [single]$weight; $b.DashStyle = 1
}
function Add-Table($s, $e) {               # three-line table: rule above and below the header, rule at the bottom
    $nr = $e.rows.Count; $nc = $e.rows[0].Count; $tw = 0; foreach ($cw in $e.colw) { $tw += $cw }
    $sh = $s.Shapes.AddTable($nr, $nc, [single]$e.x, [single]$e.y, [single]$tw, [single]($nr * $e.size * 1.6))
    $tb = $sh.Table
    try { $tb.ApplyStyle("{2D5ABB26-0587-4C30-8999-92F81FD0307C}", $false) } catch { }   # "No Style, No Grid"
    for ($c = 1; $c -le $nc; $c++) { $tb.Columns($c).Width = [single]$e.colw[$c - 1] }
    for ($r = 1; $r -le $nr; $r++) {
        $tb.Rows($r).Height = [single]($e.size * 1.5)
        for ($c = 1; $c -le $nc; $c++) {
            $cell = $tb.Cell($r, $c); $cell.Shape.Fill.Visible = 0
            $tf = $cell.Shape.TextFrame; $tf.MarginLeft = 5; $tf.MarginRight = 5; $tf.MarginTop = 2; $tf.MarginBottom = 2
            $tf.VerticalAnchor = 3
            $al = switch ($e.align[$c - 1]) { "r" { 3 } "c" { 2 } default { 1 } }
            Set-Rich $tf.TextRange ([string]$e.rows[$r - 1][$c - 1]) $e.size ($r -eq 1) $al
            if ($r -eq 1) { Set-Rule $cell 1 1.25; Set-Rule $cell 3 0.75 }
            if ($r -eq $nr) { Set-Rule $cell 3 1.25 }
        }
    }
}
function Add-Legend($s, $e) {              # items: k = dot | ring | dash, c = hex colour of the symbol, label (black text)
    $yy = [double]$e.y; $sz = if ($e.size) { $e.size } else { 14 }; $dy = if ($e.dy) { $e.dy } else { 24 }
    foreach ($it in $e.items) {
        switch ($it.k) {
            "dot"  { $c = $s.Shapes.AddShape(9, [single]($e.x + 2), [single]($yy + 4), 11, 11)
                     $c.Fill.Solid(); $c.Fill.ForeColor.RGB = (Col $it.c); $c.Line.Visible = 0; $c.Shadow.Visible = 0 }
            "ring" { $c = $s.Shapes.AddShape(9, [single]($e.x + 1), [single]($yy + 3), 13, 13)
                     $c.Fill.Visible = 0; $c.Line.ForeColor.RGB = (Col $it.c); $c.Line.Weight = [single]1.75; $c.Shadow.Visible = 0 }
            "dash" { $l = $s.Shapes.AddLine([single]$e.x, [single]($yy + 9.5), [single]($e.x + 18), [single]($yy + 9.5))
                     $l.Line.ForeColor.RGB = (Col $it.c); $l.Line.Weight = [single]1.5; $l.Line.DashStyle = 4 }
        }
        $null = Add-Text $s ($e.x + 26) $yy ($e.w - 26) 20 $it.label $sz
        $yy += $dy
    }
}

$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Add(0)
$pres.PageSetup.SlideWidth = 960; $pres.PageSetup.SlideHeight = 540
$n = $spec.slides.Count; $i = 0
foreach ($sd in $spec.slides) {
    $i++
    Write-Output ("slide {0}" -f $i)
    $s = $pres.Slides.Add($i, 12)
    $s.FollowMasterBackground = 0; $s.Background.Fill.Solid(); $s.Background.Fill.ForeColor.RGB = (Col "FFFFFF")
    if ($sd.title) { $null = Add-Text $s 40 24 880 36 $sd.title 28 $true }
    if ($sd.kicker) { $null = Add-Text $s 40 62 880 26 $sd.kicker 16 }
    foreach ($e in $sd.el) {
        switch ($e.t) {
            "text"   { $null = Add-Text $s $e.x $e.y $e.w $e.h $e.text $e.size ([bool]$e.bold) }
            "paras"  { Add-Paras $s $e }
            "img"    { Add-Img $s $e }
            "table"  { Add-Table $s $e }
            "legend" { Add-Legend $s $e }
        }
    }
    if (-not $sd.nofooter) {
        $null = Add-Text $s 40 516 400 14 "CIS 5190  |  Image2GPS" 10
        $null = Add-Text $s 820 516 100 14 ("{0} / {1}" -f $i, $n) 10 $false 3
    }
    if ($sd.notes) { $s.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = $sd.notes }
    $s.Export((Join-Path $pngDir ("slide_{0:D2}.png" -f $i)), "PNG", 1600, 900)
}
$out = Join-Path $outDir "Image2GPS_slides.pptx"
$open = @($app.Presentations | Where-Object { $_.FullName -eq $out }).Count -gt 0
if ($open) { $out = Join-Path $outDir "Image2GPS_slides_new.pptx" }    # the old deck is open in PowerPoint: do not touch it
if (Test-Path $out) { Remove-Item $out -Force }
$pres.SaveAs($out, 24)
$pres.Close()
if ($app.Presentations.Count -eq 0) { $app.Quit() }                    # never close PowerPoint while the user has files open
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
Write-Output "written $out ($n slides)"

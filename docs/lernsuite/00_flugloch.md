# 00 – Das Flugloch: was falsch war, was jetzt gilt, wie du es vorstellst

Stand 30.11.2026 abends. Dieses Kapitel erklärt **nur dieses eine Thema**. Alle Zahlen der Lernsuite folgen der neuen Regel. Die alte Lernsuite liegt im Archiv (`docs/archive/lernsuite_bis_2026-11-30_alte_fluglochregel/`), nicht zum Lernen.

## 1. In einem Satz

Eine Spur, die am Flugloch abreißt, ist **kein** Beweis, dass die Biene in den Stock gegangen ist. Fängt genau dort gleich ein neues Spurstück an, ist sie noch da. Die Methode zählt ein Ende deshalb nur als gesehen, wenn es einen positiven Beleg gibt. Alles andere ist **zensiert**: „mindestens so lange da“.

## 2. Was die alte Regel tat und warum das falsch war

**Die alte Regel:** Endet eine Spur in einem schmalen Streifen unter der Oberkante des Bretts (25 px = 0,63 Bienenlängen), gilt das als „in den Stock gegangen“, also als gesehenes Ende. Endet sie woanders zwischen zwei Nachbarinnen, gilt sie als „in die Traube“ (zensiert).

**Was die Handklicks zeigen** (Val V1 + Trainingsfenster TR01–TR03, 79 Bienen, die du selbst in den Stock verfolgt hast):
- Bienen verschwinden im Median **1,07 Bienenlängen** unter der Oberkante, nur **5 %** davon innerhalb des alten Streifens, **100 %** innerhalb von 1,5 Bienenlängen. Der Streifen war nie an echten Eingängen kalibriert.
- **89 %** der alten „in den Stock“-Enden in 2123 waren Spurabrisse: Innerhalb von 1 s und einer Bienenlänge begann dort ein neues Spurstück. Die Biene war also noch da.

**Die Folge, entgegengesetzt in beiden Aufnahmen:**
- **2123:** Abrisse lagen im Streifen und zählten als kurzer, beendeter Aufenthalt. Das drückt den Anteil nach unten.
- **2125:** Dieselben Abrisse lagen knapp unter dem Streifen und wurden zensiert. Das schiebt den Anteil nach oben.
- Der Unterschied zwischen den Aufnahmen kam also zum großen Teil aus dieser Regel, nicht von den Bienen.

**Was es nicht war:** die Traubenregel („≥ 2 Nachbarinnen“). Sowohl „Traube“ als auch „verloren“ sind zensiert. Diese Regel schiebt ein Ende nur zwischen zwei zensierten Typen hin und her.

## 3. Wie ein Aufenthalt jetzt anfängt und endet

Die Reihenfolge der Prüfung:
1. **Abriss-Regel (zuerst):** Beginnt innerhalb von **1 s** und **1 Bienenlänge** ein anderes Spurstück, ist das Ende ein **Abriss** (zensiert). Umgekehrt gilt dasselbe: Endet dort gerade ein Stück, ist der Start ein Abriss, also **keine Ankunft**.
   - *Warum 1 s und 1 Bienenlänge:* 1 s ist so lange, wie der Tracker selbst auf eine verlorene Biene wartet. Eine Bienenlänge ist der Abstand, in dem eine Biene in dieser Zeit wieder auftaucht.
2. **Flugloch:** Ein Ende innerhalb von **1,5 Bienenlängen** unter der Oberkante = **in den Stock** (gesehen). Ein Start dort = **aus dem Stock** (Ankunft).
   - *Warum 1,5:* Dort verschwinden alle von Hand verfolgten Bienen (Val und Training).
3. **Vorderkante:** Ein Ende innerhalb von 1 Bienenlänge vor der Vorderkante = **über die Kante weg** (gesehen). Ein Start dort = **über die Kante gekommen** (Ankunft).
4. **Traube:** Sonst gilt: ≥ 2 Nachbarinnen in einer Bienenlänge = zensiert. Ohne Nachbarinnen heißt es „verloren“, ebenfalls zensiert.
5. **Unverändert:** über die Brettlinie = gesehen; Bildrand und Clipende = zensiert.

**Kurz gesagt: zwei Bänder, in denen ein Ende als gesehen zählt.**
- **Oben das Flugloch-Band (1,5 Bienenlängen):** rein in den Stock oder raus aus dem Stock.
- **Unten das Vorderkanten-Band (1 Bienenlänge):** weg vom Brett (gelaufen oder abgeflogen) oder aufs Brett gekommen.
- **Dazwischen** endet eine Spur nur zensiert, außer sie kreuzt die Brettlinie an der Seite.
- So bewegen sich die Bienen hier auch: Von den 80 gesehenen Abgängen auf Val gingen 57 in den Stock, 15 liefen über die Vorderkante, nur 8 flogen ab. Fliegt eine Biene mitten vom Brett ab, ist ihr Ende zensiert. Das ist selten, und der Fehler daraus steckt in der Messung auf den Clips (Station 7).

In 2125 gilt alles in Bienenlängen (eine Biene dort = 60 px statt 40 px). Das Flugloch-Band ist dort also 90 px breit. Entlang der ganzen Stockbreite liegen die Spurenden am Flugloch im Median bei 0,74–1,32 Bienenlängen, also innerhalb des Bands (Geometrie-Check 30.11. aus den Spurenden in Fünfteln der Bildbreite, ohne Labels).

**Nebenwirkung, die du kennen solltest:** Über das Flugloch-Band wird nie gestitcht. Das breitere Band ändert deshalb auch ein paar Spuren. Das ist der Grund, warum sich F1 und „ganz verfolgt“ leicht bewegt haben.

## 4. Was sich geändert hat

| | vorher (alte Regel) | jetzt |
|---|---|---|
| τ aus den eigenen Daten (2123 ohne Test) | 12 s [10–14] | **4,5 s** (Fit 4,37 [2,73–6,94]) |
| zwei Sorten Aufenthalte | ~3 s und ~100 s | **~1,6 s (24 %) und ~72 s (76 %)** |
| Anteil verweilt 2123 (ganze Aufnahme) | 43 % | **77 % [75–79]**, n = 3.591 Ankünfte |
| je 5 min (2123) | 37–49 % | **74–83 %**, kein klarer Verlauf |
| Anteil verweilt 2125 | 72 % | **81 % [75–86]**, n = 538 |
| zensiert 2123 / 2125 | 54 % / 81 % | **73 % / 83 %** |
| Testclip-Fehler Val / Test 2123 / Test 2125 | −6 / −24 / +14 Punkte | **−9 / −14 / +3** |
| F1 verweilen Val / Test 2123 / Test 2125 | 0,72 / 0,58 / 0,65 | **0,69 / 0,66 / 0,76** |
| „Spurende = Ende“-Baseline (Val) | 7 % statt 63 % | **18 % statt 92 %** |
| Mensch gegen Modell, ganz verfolgt (selten / manchmal / oft verdeckt) | 92–75 / 88–33 / 65–26 % | **92–79 / 88–33 / 65–26 %** |

**Was gleich bleibt:** Detektor (AP50 0,98 / 0,97, Baseline 0,69 / 0,30), Tracker (ByteTrack, Einstellungen), Stitching (≤ 1 s, ≤ 20 px, nie über das Flugloch), Kaplan–Meier, die Metriken, die Testclips, die Handwahrheit.

**Was „verweilt“ jetzt bedeutet:** länger als 4,5 s auf dem Brett. Etwa drei Viertel der ankommenden Bienen bleiben länger, ein Viertel geht schnell durch (~1,6 s im Mittel). Die Wächter-Literatur (Moore et al. 1987: Wach-Bouts 13–40 s) liegt klar auf der „verweilt“-Seite.

## 5. Warum trotzdem 73 % / 83 % zensiert sind und warum das kein Fehler ist

Deine erste Frage war: „81 % zensiert kann nicht stimmen.“ Die Antwort:
- **Zensiert heißt: Die Spur ist abgerissen, während die Biene noch da war.** Wie es danach weitergeht, wissen wir nicht sicher. Das neue Spurstück daneben ist vermutlich dieselbe Biene, beweisen lässt sich das aber nicht: In einer Traube kann es auch die Nachbarin sein. Deshalb klebe ich die Stücke nicht zusammen. Der alte Aufenthalt zählt bis zum Abriss als „mindestens so lange“, das neue Stück zählt nicht als neue Ankunft. So entsteht weder eine erfundene Dauer noch eine doppelte Biene. Für die meisten dieser Enden ist das sogar belegt, denn dort beginnt sofort ein neues Spurstück: in 2123 bei 2.345 von 2.625 zensierten Enden, in 2125 bei 342 von 449.
- Dass Spuren in Trauben abreißen, ist eine Eigenschaft des **Trackers**, nicht der Bienen. Von Hand sind auf den Clips nur 37–38 % der Ankünfte zensiert (Val 38 %, Testclip 2125 37 %), weil du durch Trauben hindurch verfolgen kannst.
- **Wie viele Bienen ohne Nummernwechsel verfolgt werden, ist gemessen:** „ganz verfolgt“ = eine einzige Spur deckt mindestens 80 % des Aufenthalts ab. Das gelingt bei **40 % / 33 % / 37 %** der Bienen (Val / Test 2123 / Test 2125; n = 167 / 288 / 159; Wilson-Intervalle [32–47] / [28–39] / [30–45]). Im Median zerfällt ein Aufenthalt in **4 / 5 / 4 Spurstücke**. Zum Vergleich der Mensch beim zweiten Klicken derselben 10 s: 86 %, das Modell dort 54 %.
- **Kaplan–Meier ist genau dafür gemacht:** Eine zensierte Biene zählt mit, solange man sie sieht, und fällt dann heraus. Sie wird nicht als „gegangen“ gezählt.
- Die einzige ehrliche Alternative wäre ein **falsches** Ende, also ein erfundener kurzer Aufenthalt. Genau das hat die alte Regel am Flugloch gemacht.
- **Senken lässt sich die Zensur nur mit besserem Tracking durch Trauben** (Trauben Biene für Biene labeln, Markierung/RFID). Das bleibt der nächste Schritt.

## 6. Wie du es morgen vorstellst

- **Folie 2, Station 5, Kasten ③:** „Abriss = zensiert“. Reißt eine Spur ab und beginnt gleich daneben eine neue, ist die Biene noch da: mindestens so lange. „In den Stock“ zählt nur am Flugloch und nur, wenn dort keine Spur weiterläuft.
- **Station 6:** τ = 4,5 s aus den eigenen Daten: zwei Sorten Aufenthalte, kurz (~1,6 s) und lang (~72 s).
- **Demo mit Zählerkarte:** Am Ende stehen erkannt 30, passiert 3, verweilt 21. *Warum so wenige „passiert“?* „Passiert“ zählt nur, wenn Anfang und Ende gesehen sind. Ein kurzer Aufenthalt, der in einem Abriss endet, ist zensiert und zählt nirgends. Ein Folgestück nach einem Abriss zählt nicht noch einmal. Die Karte zählt also, was sicher ist; den Anteil rechnet Kaplan–Meier.
- **Folie 3:** Neue Zahlen, siehe §4. Die Kernaussage: **77 % der ankommenden Bienen bleiben länger als 4,5 s.**
- **Ehrlich bleiben, falls gefragt wird, wann der Test lief:** „Die Testclips habe ich ausgewertet, nachdem die Flugloch-Regel feststand. Die Regel selbst stammt aus Handklicks auf Val und Training, nicht aus dem Test. Vorher hatte ich eine Regel mit zu schmalem Flugloch-Band. Die hat Spurabrisse als Eingänge gezählt. Aufgefallen ist mir das, weil in 2125 auffällig viel zensiert war und die Testclips in beide Richtungen danebenlagen. Die Ursache habe ich dann an den Handklicks auf Val und Training gefunden und korrigiert.“ Sag **nicht**, der Test sei „genau einmal“ und blind gelaufen. Das stimmt für diese Zahlen nicht, und das Testprotokoll im Repo zeigt beide Läufe.

## 7. Grenzen, die du kennen musst

- **τ ist empfindlich.** Mit einer Mindestdauer von 0,5 s statt 0,25 s ergibt der Fit 6,8 s. Mit 0 s ergibt er 0,9 s: Dann kommen 1.336 Schnipsel ≤ 0,25 s dazu (324 davon nur ein Bild lang), und der schnelle Prozess beschreibt Detektor-Flackern statt Durchgänge. Die Grenze trennt dann Flackern von Bienen, nicht Durchgang von Verweilen. Von Hand ist kein Aufenthalt kürzer als 0,68 s. Rechnet man mit 0 s drei Prozesse (Flackern, Durchgang, Verweilen), liegt die Grenze zum Verweilen bei 5,4 s, nah an 4,5 s. Das BIC bevorzugt drei Prozesse (0,5 s / 6,9 s / 132 s; BIC 6.776 gegen 6.828). Mit dieser Grenze läge τ bei 15 s. Die 0,5-s-Komponente ist vermutlich Flackern kurzer Spurstücke. Antwort im Q&A: Die Methode (Sibly) teilt in zwei Prozesse. Die Intervallbreite [2,7–6,9] gilt nur für diese Wahl.
- **Test 2123 −14 Punkte [−24, −3]:** Das Modell unterschätzt dort den Anteil. Das Intervall schließt 0 aus.
- **Die Hand-Daten von V1 zeigen keine zwei Prozesse** (n = 57, p = 0,61). Zu wenige Ankünfte, um das zu sehen.
- **Ein guter fester Tipp ist ähnlich gut.** Den Val-Anteil von Hand (92 %) auf die Testclips übertragen, läge im Mittel 9 Punkte daneben, das System 8. Was das System voraushat: ein Urteil pro Biene, die Verteilung der Dauern, Fenster über die Zeit.

**Quellen:** `reports/tracking/censoring_audit/summary.md` (Zerlegung, Kandidaten), `reports/survival/…_fr1_40_fp40/summary.md` (τ), `reports/share/…__tau4.5_final_C3/summary.md` (Anteile, Fenster), `reports/test/c3_after_test/` (Testclips), `reports/tracking/human_ceiling/human_reference_C3.md` (Mensch gegen Modell); Entscheidungen 114 und 115.

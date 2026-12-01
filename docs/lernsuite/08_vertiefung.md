# 08 – Vertiefung: jedes Detail, das gefragt werden kann (Stand 30.11.2026 spätabends)

Dieses Kapitel ist zum Verstehen da, nicht zum Vortragen. Jeder Abschnitt folgt demselben Muster:
- **So funktioniert es:** der Mechanismus
- **Warum so:** die Begründung, gegen die Alternative
- **Nachfrage:** die kritische Frage dazu und deine Antwort

Alle Zahlen stehen in [02_zahlen.md](02_zahlen.md). Die englischen Quellen sind `docs/method/*.md` und `docs/results/*.md`.

---

## 1. Daten, Split, Labels

**So funktioniert es**
- Zwei Aufnahmen vom Flugloch, je 30-s-Sequenzen mit 59,94 Bildern/s im Hochformat:
  - **2123:** Training, Val und Test
  - **2125:** ein anderer Aufbau, nur Test; die Kamera ist näher, eine Biene ist ~60 px statt ~40 px lang
- **Split nach Zeit** (`splits/split_v1.json`, eingefroren): zusammenhängende Blöcke mit 30 s Puffer dazwischen.
- **92 Bilder mit 5.851 Bienen** als Masken gelabelt (40 Training, 12 Val, 40 Test), mit SAM 2.1 als Klickhilfe in X-AnyLabeling:
  - Val und Test komplett von Hand.
  - Im Training hat ein erstes Modell (M1) in Runde 2 vorgelabelt, und du hast korrigiert.
- **Labelrichtlinie v1.2:** Was als Biene zählt, was eine Traube ist und was unsicher ist, steht schriftlich und versioniert. Trauben und Unsicheres werden als Ignore-Regionen markiert (`bee_crowd`, `unsure`).
- **Wahrheit für Aufenthalte:** ein eigenes Klick-Werkzeug. Pro Biene klickst du Start und Ende mit Typ (aus dem Stock, gelandet, in den Stock, abgeflogen, in die Traube …), dazu alle 10 Bilder einen Wegpunkt. Insgesamt 873 Bienen, im Schnitt etwa 2,2 Minuten Klicken pro Clipsekunde (526 Minuten insgesamt).

**Warum so**
- **Split nach Zeit statt zufällig:** Nachbarbilder sind fast identisch. Ein Zufallssplit würde dieselbe Szene in Training und Test legen, und der Test würde Auswendiglernen messen (S.186–194).
- **Vorlabels nur im Training:** Ein Modell darf nie als Richter über Val oder Test dienen (S.46). Im Training ist es erlaubt, solange du korrigierst.
- **Ignore-Regionen statt Raten:** Wo auch du die Wahrheit nicht kennst, wird das Modell weder belohnt noch bestraft.

**Nachfrage: „Sind 40 Trainingsbilder nicht viel zu wenig?“** Jedes Trainingsbild enthält rund 80 Bienen, 40 Bilder sind 3.154 Bienen. Die Lernkurve ist ab 10 Bildern flach: 10 Bilder 0,97, 40 Bilder 0,98. 6.644 fremde Bilder (Sledevič) bringen nichts dazu; nur fremde Bilder ergeben 0,91. Bessere Daten schlagen mehr Daten (S.83–84).

**Nachfrage: „Wie gut labelst du selbst?“** Zwei Val-Bilder hast du blind ein zweites Mal gelabelt: F1 0,968 gegen dein erstes Label. Der Detektor erreicht auf denselben Bildern 0,962. Bei Aufenthalten hast du 10 s von V1 blind ein zweites Mal geklickt (V1b): 86 % ganz verfolgt, Urteil „länger als 5 s“ F1 0,97.

---

## 2. Finden: der Detektor (YOLO26s-seg)

**Was das Modell ausgibt:** pro Bild für jede Biene eine Maske (welche Pixel gehören zu *dieser* Biene), eine Box und eine Konfidenz (0–1: wie sicher das Modell ist, dass es eine Biene ist). Das nennt man Instanzsegmentierung.

**Aufbau, von vorne nach hinten**

| Teil | was er tut | bei uns |
|---|---|---|
| **Rückgrat (Backbone)** | macht aus dem Bild Merkmalskarten: erst Kanten, dann Texturen, dann Teile (Streifen, Flügel), dann ganze Objekte | Faltungsschichten mit Schritt 2 (jede halbiert die Auflösung), C3k2-Blöcke, SPPF (Kontext in mehreren Fenstergrößen), C2PSA (Selbstaufmerksamkeit auf der gröbsten Karte) |
| **Hals (Neck)** | mischt grobes „was“ mit feinem „wo“ | FPN + PAN: die grobe Karte wird hochskaliert und mit den feineren verbunden, und wieder zurück |
| **Kopf (Head)** | pro Rasterzelle auf drei Karten (P3 / P4 / P5, Schritt 8 / 16 / 32 px): Biene ja/nein, Box, 32 Masken-Gewichte | ankerfrei: jede Zelle sagt direkt die Abstände zu den vier Boxseiten |
| **Prototypen-Zweig** | 32 bildweite Grundmuster in Schritt 4 | Maske einer Biene = gewichtete Summe der 32 Grundmuster mit ihren 32 Gewichten, auf ihre Box zugeschnitten (YOLACT-Prinzip) |

- Eine 40-px-Biene liegt auf P3 (8 × 8 px pro Zelle) über etwa 5 × 3 Zellen. Deshalb werden kleine Objekte vor allem auf P3 gefunden, und deshalb wird das Bild **nie verkleinert** (1088 px Breite).
- Mehrere Zellen melden dieselbe Biene. **NMS 0,7** behält die sicherste und wirft überlappende Boxen weg. Den NMS-freien Kopf von YOLO26 haben wir getestet: Er erzeugte doppelte Bienen, die Spuren zerrissen.

**Welche Schichten trainiert werden**
- **Alle.** Das ist volles Fine-Tuning, nichts ist eingefroren.
- **Start:** Gewichte, die Ultralytics auf COCO vortrainiert hat (118.000 Fotos, 80 Alltagsklassen).
- **Übernommen werden** alle Schichten, deren Form passt: Rückgrat, Hals, Box- und Maskenteile des Kopfes.
- **Neu beginnen** nur die Ausgabeschichten für die Klassen, weil COCO 80 Klassen hat und wir eine („bee“).
- **Warum alle trainieren:** Mit 40 Bildern und 3.154 Bienen ist genug da, damit auch das Rückgrat lernt, wie Bienen von oben aussehen. Die vortrainierten Filter für Kanten und Texturen sind ein guter Start, deshalb reicht eine kleine Lernrate.
- **Warum nicht von null:** Ohne Vortraining müsste das Netz Kanten und Formen erst lernen. Dafür reichen 40 Bilder nicht (Transfer Learning, S.233–250).

**Trainingsrezept**

| Einstellung | Wert | warum |
|---|---|---|
| Bildgröße | 1088 px | Bienen sind schon klein; verkleinern würde sie unter das Raster von P3 drücken |
| Optimierer | AdamW, Lernrate 0,001 | Rezept von Ultralytics für kleine Datensätze; passt die Schrittweite pro Gewicht an |
| Batch | 4 (nbs 4) | jeder Batch ist ein Optimierungsschritt |
| Augmentation | Mosaik (4 Bilder in einem), Spiegeln, Farbe (HSV), Skalierung, Verschiebung | erhält das Label (S.270); ohne Augmentation −0,02 AP50:95 |
| Epochen | bis 300, Abbruch nach 100 ohne Gewinn; v1 stoppte nach 207 | gegen Überanpassung |
| Seeds | 0 und 1 | Seed-Streuung messen (S.44); v1 = Seed 0 |
| Trauben | im Trainingsbild grau übermalt | keine widersprüchlichen Signale aus Gebieten ohne Wahrheit |
| Rechner | Kaggle-GPU, privat; nur Training und Val dort, Test nie | Lizenz und Testhygiene |

**Bewertung**
- Ein Treffer ist eine Maske mit IoU ≥ 0,5 zur Handmaske.
- **AP50** = Fläche unter der Precision-Recall-Kurve über alle Konfidenzen.
- **Betriebspunkt** = Konfidenz 0,559, das beste F1 auf Val. Dort findet das Modell im Test 97 % (2123) bzw. 94 % (2125) der Bienen, und 95 % bzw. 92 % seiner Detektionen sind echte Bienen.
- **AP50 0,98 heißt nicht „98 % gefunden“.** Es ist eine Fläche über alle Schwellen. Die Treffer am Betriebspunkt stehen in der Zeile darüber.

**Warum dieses Modell**
- YOLOv8, YOLO11 und YOLO26 sind auf unseren Daten gleich gut (innerhalb der Seed-Streuung).
- Größe s ist die kleinste, die keine Bienen verliert. n (3,1 Mio. Parameter) zeigt eine Tendenz, Bienen zu übersehen (innerhalb der Streuung, deshalb nicht behauptet), m (27 Mio.) bringt nichts.
- SAM 3 erkennt „bee“ ohne Labels (AP50 0,958), braucht aber 1,6 s pro Bild bei 75-facher Größe. Unser Detektor braucht 0,1 s pro Bild auf der Mac-CPU.

**Lernkurve und fremde Daten:** 10 eigene Bilder ergeben 0,97, 40 Bilder 0,98. 6.644 fremde Bienenbilder (Sledevič) dazu ändern nichts, nur fremde Bilder ergeben 0,91. Bessere Daten schlagen mehr Daten (S.83–84).

**Baseline ohne Lernen** (S.30): Hintergrund als Median abziehen, nach Farbe filtern, Flecken trennen. Ergebnis: auf Val 0,64; im Test 0,69 auf 2123 und nur **0,30** auf 2125. Das gelernte Modell überträgt sich (0,98 → 0,97), die Baseline nicht.

**Nachfrage: „Ist die 0,98 nicht geschönt, weil Trauben nicht zählen?“** Sie gilt für Bienen, die man einzeln erkennen kann. Im Test fielen 533 Detektionen in Ignore-Regionen und zählten weder als richtig noch als falsch. Genau dort, in den Trauben, liegt die Grenze des Systems. Das ist ehrlich benannt, nicht versteckt.

**Nachfrage: „Warum haben Sie nicht die Rückgrat-Schichten eingefroren?“** Bei so wenigen Daten wäre das eine Option gegen Überanpassung. Hier zeigt sich keine: Val und Test liegen gleich (0,984 gegen 0,983), und auch die neue Aufnahme hält (0,97). Einfrieren habe ich nicht getestet; ohne Anzeichen von Überanpassung gab es keinen Grund dafür.

---

## 3. Verfolgen: ByteTrack und Stitching

**Grundidee (Tracking-by-Detection):** Der Detektor findet in jedem Bild die Bienen. Der Tracker entscheidet nur, welche Detektion im neuen Bild zu welcher Spur aus dem letzten Bild gehört. Er sieht keine Pixel, nur Boxen und Konfidenzen.

**Ein Bild im Detail** (unsere Einstellungen, Standard in Klammern):
1. **Vorhersage:** Jede Spur hat einen Kalman-Filter mit Position, Größe und Geschwindigkeit der Box. Er sagt voraus, wo die Box im neuen Bild sein sollte (Annahme: konstante Geschwindigkeit).
2. **Detektionen sortieren:**
   - **gut erkennbar:** Konfidenz ≥ **0,6** (0,25)
   - **unsicher:** zwischen 0,1 und 0,6; das sind oft halb verdeckte Bienen
   - unter 0,1: verworfen
3. **Runde 1, gut erkennbare:**
   - Sie werden den vorhergesagten Boxen aller Spuren zugeordnet, auch den gerade verlorenen. Gelöst wird optimal mit dem Ungarischen Algorithmus.
   - Kosten = 1 − IoU × Konfidenz. Ein Paar zählt nur, wenn die Kosten ≤ **0,7** (0,8) sind, also IoU × Konfidenz ≥ 0,3.
4. **Runde 2, unsichere:**
   - Nur die noch offenen Spuren, die im letzten Bild noch gesehen wurden, dürfen eine unsichere Detektion nehmen.
   - Hier zählt die reine Überlappung, Schwelle IoU ≥ 0,5.
   - **Das ist der Kern von ByteTrack:** Eine Biene, die halb unter einer anderen steckt und deshalb nur 0,3 Konfidenz bekommt, wird weiterverfolgt statt verloren.
5. **Neue Spur:** Eine gut erkennbare Detektion ohne Partner startet nur dann eine neue Spur, wenn ihre Konfidenz ≥ **0,7** (0,25) ist. Unsichere Detektionen starten nie eine Spur.
6. **Verlorene Spur:** Eine Spur ohne Partner gilt als verloren, wartet aber **1 s = 60 Bilder** (Standard: 30 Bilder, bei unseren 60 Bildern/s also nur 0,5 s). Taucht die Biene in dieser Zeit wieder auf, bekommt sie ihre alte Nummer zurück, sonst wird die Spur beendet.

**Warum diese Schwellen**
- Gewählt auf dem Val-Clip in einer Suche über Schwellen und Puffer.
- **Neue Spur erst ab 0,7:** Flackernde Fehlalarme sollen keine Spuren starten. Mit den Standardwerten entstanden 1.435 Nummern in 30 s für 167 Bienen, eingestellt sind es 714.
- **Sicher ab 0,6:** Nur klare Bienen ziehen in Runde 1 Spuren an sich.
- **1 s Puffer:** ein Kompromiss: länger warten fängt längere Verdeckungen ab, erhöht aber die Gefahr, dass eine andere Biene die Nummer übernimmt; gewählt auf Val. Dieselbe 1 s steckt im Stitching und in der Abriss-Regel.

**Stitching (offline, nach dem Tracker)**
- Jedes offene Ende wird mit jedem offenen Start kombiniert, der höchstens **1 s später und 20 px entfernt** beginnt (eine halbe Bienenlänge; in 2125 deshalb 30 px).
- Alle Paare werden auf einmal optimal zugeordnet: Kosten = Abstand/20 px + Lücke/1 s. Jedes Ende und jeder Start wird höchstens einmal benutzt.
- **Ein Ende im Flugloch-Band wird nie verlängert:** Dort geht eine Biene rein, und daneben kommt eine andere raus.
- **Wirkung:** „ganz verfolgt“ 35 → 40 %, 553 → 470 Stücke. Anteil und F1 bleiben fast gleich.

**Warum ByteTrack und nicht andere**
- **ByteTrack** nutzt die halb verdeckten Bienen, braucht kein Zusatzmodell und ist deterministisch.
- **Appearance-Tracker** (BoT-SORT mit ReID, Deep OC-SORT) lernen Merkmale an Menschen. Alle Bienen sehen gleich aus.
- **OC-SORT** nimmt fast gerade Bewegung an, aber Bienen drehen auf der Stelle.
- **Kameraausgleich** ist nutzlos, weil die Kamera fest steht.
- **Neu nachgerechnet** (Val, aktuelle Regel): Beim Anteil liegt P1 am nächsten (−0,09). Kein anderer ist besser; die meisten liegen gleichauf, OC-SORT ist klar schlechter (−0,22). Beim F1 ist CoTracker3 als Bewegungsmodell knapp besser (0,72 gegen 0,69) und wäre nach der Regel des Finales Sieger; die Entscheidung, bei ByteTrack zu bleiben, ist eine bewusste Abweichung (Frage 24).

**Nachfrage: „Wie oft verbindet das Stitching falsche Bienen?“** Gemessen an deinen Ja/Nein-Antworten auf Trainingssequenzen: 25 von 45 entscheidbaren verbundenen Paaren waren dieselbe Biene, also 56 % [41–69]. Die Paare wurden vor allem dort abgefragt, wo das Modell unsicher war; bei den zufällig gezogenen waren es 5 von 8 (62 % [31–86]). Ehrlich: Gut 4 von 10 Verbindungen könnten falsch sein. Deshalb sind die Grenzen eng (1 s, 20 px). Am Anteil ändert das Stitching unter der aktuellen Regel kaum etwas, weil ein Abriss ohnehin als „mindestens so lange“ zählt.

**Nachfrage: „Warum keine Re-Identifikation?“** Ausprobiert: Ein eigenes Identitätsnetz unterscheidet Biene und Nachbarin gut (AUC 0,80–0,83); eigene Merkmalsvektoren pro Detektion trennen sie Bild für Bild sogar mit AUC 0,98. Es bringt aber keinen Gewinn, denn eine verdeckte Biene hat gar keine Detektion. Das Netz kann dann nur einen Wechsel gegen einen Abriss tauschen. 87 % der Verwechslungen passieren nach einer Verdeckung.

**Nachfrage: „Warum nicht einfach einen größeren Puffer, etwa 3 s?“** Dann wartet eine Spur länger, und die Gefahr steigt, dass eine andere Biene ihren Platz einnimmt und die Nummer übernimmt. Auch das Verlinken über 2–3 s mit wachsendem Suchradius wurde getestet: schlechter (F1 0,43–0,57), weil die größere Suche verschiedene Bienen verbindet.

---

## 4. Vom Spurstück zum Aufenthalt

**So funktioniert es**
- **Auf dem Brett** = der Maskenschwerpunkt liegt im Brett-Polygon (ROI v1, pro Aufnahme). Lücken bis 0,25 s werden überbrückt (Flackern).
- Jedes offene Ende und jeder offene Start bekommt einen **Typ**. Geprüft wird in dieser Reihenfolge:
  1. **Abriss:** Ein anderes Stück beginnt oder endet innerhalb von 1 s und 1 Bienenlänge. Dann ist das Ende zensiert und der Start keine Ankunft.
  2. **Flugloch-Band** (1,5 Bienenlängen): Ende = in den Stock (gesehen), Start = aus dem Stock (Ankunft).
  3. **Vorderkanten-Band** (1 Bienenlänge): Ende = weg vom Brett (gesehen), Start = aufs Brett gekommen (Ankunft).
  4. **Traube:** ≥ 2 Nachbarinnen in 1 Bienenlänge. Ende zensiert, Start keine Ankunft.
  5. **Sonst:** Ende „verloren“ (zensiert), Start „aufgetaucht“ (Ankunft).
- Die Brettlinie an der Seite, der Bildrand und der Clipanfang bzw. das Clipende sind geschlossene Enden.
- Alles gilt in **Bienenlängen**: in 2123 40 px, in 2125 60 px.

**Warum so**
- **Ein Ende zählt nur mit positivem Beleg.** Sonst wird aus jedem Abriss ein erfundener kurzer Aufenthalt.
- **1 s** ist die Wartezeit des Trackers. **1 Bienenlänge** ist so weit, wie eine Biene in der Zeit kommt.
- **1,5 Bienenlängen** am Flugloch: so gewählt, dass alle 79 von Hand in den Stock verfolgten Bienen hineinfallen (Median 1,07, 90 % bis 1,25). Das Band ist an genau diesen Bienen geeicht; geprüft wird es erst durch die Clips.

**Nachfrage: „Ist der Abriss wirklich dieselbe Biene?“** Nicht sicher, und darum klebe ich nichts zusammen. Ich nutze nur, was sicher ist: Die alte Biene war mindestens bis hier da, und das neue Stück ist keine neue Ankunft. Wäre es doch eine andere Biene, zum Beispiel eine, die gerade aus dem Stock kommt, fehlt mir eine Ankunft. Das ändert n mehr als den Anteil.

**Nachfrage: „Warum ist die Traubenregel noch drin?“** Sie greift nur noch bei 3 % der Enden. Beide Regeln zensieren, also ändert sie den Anteil kaum.

---

## 5. Kaplan–Meier im Detail

**So funktioniert es**
- S(t) = Produkt über alle gesehenen Enden u ≤ t von (1 − d_u / n_u).
  - n_u = wer gerade noch beobachtet wird
  - d_u = wer genau jetzt geht
- Ein zensierter Aufenthalt zählt in n_u, solange man ihn sieht, und fällt dann ohne Schritt heraus. Beispiel mit fünf Bienen und Tabelle: [01 §5a](01_methode.md).
- **Anteil = S(τ)** auf Ankünften > 0,25 s.

**Drei Lesarten**, nur (a) ist die Hauptzahl:

| Lesart | 2123 | wozu |
|---|---|---|
| **(a) Ankünfte > 0,25 s, verloren = zensiert** | **0,77** | Hauptzahl |
| (a0) alle Ankünfte | 0,66 | Flacker-Schnipsel zählen als Durchgänger |
| (b) alle Aufenthalte, unbekannter Anfang als zensiert | 0,95 | nur Vergleich, nach oben verzerrt |

**Unsicherheit**
- **Cluster-Bootstrap über 30-s-Sequenzen** (500-mal): Ganze Sequenzen werden gezogen, weil Aufenthalte derselben 30 s Licht, Gedränge und teils dieselben Bienen teilen.
- **Greenwood** (die Formel aus dem Lehrbuch) nimmt unabhängige Aufenthalte an und wäre zu schmal.

**Warum so**
- **Mittelwert:** Er zählt Abrisse als kurz und ist bei zensierten langen Aufenthalten gar nicht definiert. Statt eines Mittelwerts zeigst du die Kurve, und als Kennzahl dazu den gekürzten Mittelwert bis 30 s (19,3 s).
- **Nelson–Aalen** gibt praktisch dieselbe Kurve.
- **Cox-Regression** ist für Einflussgrößen da; eine solche Frage haben wir nicht.

**Nachfrage: „Zählen die Ankünfte Bienen oder Besuche?“** Besuche. Eine Biene, die dreimal kommt, zählt dreimal. Der Anteil ist ein Anteil der Ankünfte.

**Nachfrage: „Warum ist der Anteil der Bienen im Standbild nicht 77 %?“** Verweiler bleiben rund 44-mal so lange wie Durchgänger. Deshalb gehören etwa 99 % der Bienen-Sekunden auf dem Brett zu Verweilern. Ein Foto zeigt fast nur Verweiler; die Imkerfrage „wer bleibt?“ zählt aber Ankünfte.

---

## 6. τ im Detail

**So funktioniert es**
- **Modell:** S(t) = p · e^(−t/1,6) + (1 − p) · e^(−t/72), mit p = 0,235.
- **Fit per Maximum Likelihood:** Ein gesehenes Ende trägt seine Dichte bei, ein zensiertes seine Überlebenswahrscheinlichkeit („mindestens t“). Ausführlich im Kasten direkt darunter.

**Dichte gegen Überlebenswahrscheinlichkeit, an zwei Bienen erklärt**

Maximum Likelihood heißt: Man sucht die Werte (p und die beiden Mittelwerte), unter denen die beobachteten Daten am wahrscheinlichsten sind. Jede Biene steuert einen Faktor bei, alle Faktoren werden multipliziert. Was eine Biene beisteuert, hängt davon ab, **was man über sie weiß**:

| | Biene A: Ende gesehen bei 3 s (ins Loch) | Biene B: zensiert bei 3 s (Spur abgerissen) |
|---|---|---|
| was man weiß | Sie ging **genau bei 3 s** | Sie war **mindestens 3 s** da; wann sie ging, ist unbekannt |
| ihr Faktor | Dichte f(3): wie wahrscheinlich ein Ende genau jetzt ist | Überleben S(3): wie wahrscheinlich es ist, dass jemand 3 s überhaupt erreicht |
| Formel | f(t) = p/1,64 · e^(−t/1,64) + (1−p)/72 · e^(−t/72) | S(t) = p · e^(−t/1,64) + (1−p) · e^(−t/72) |
| Wert mit dem Fit | 0,033 pro Sekunde | 0,77 |
| von welcher Sorte? | 31 % Verweiler | 95 % Verweiler |

- **Die Überlebenswahrscheinlichkeit S(3)** ist einfach der Anteil der Bienen, die nach 3 s noch da sind. Ein Durchgänger ist das nur mit e^(−3/1,64) = 16 %, ein Verweiler mit e^(−3/72) = 96 %. Gewichtet mit 23,5 : 76,5 ergibt das 0,77. Mehr weiß man über Biene B nicht, also ist das ihr ganzer Beitrag.
- **Die Dichte f(3)** ist die Wahrscheinlichkeit, genau in diesem Moment zu gehen (pro Sekunde). Bei Biene A weiß man mehr, nämlich auch, dass sie bei 3 s gegangen ist.
- **Was das bewirkt:** Biene B zieht den Fit Richtung „lange Aufenthalte sind häufig“, denn nur Verweiler kommen leicht über 3 s. Biene A mit ihrem Ende bei 3 s passt eher zu einem Durchgänger. Die Spalte „von welcher Sorte“ ist genau Schritt 2 des EM-Algorithmus unten. Die 31 % findest du auch in der Tabelle [01 §5b](01_methode.md) wieder (3 s → 31 %).
- **Warum man zensierte Bienen nicht weglässt und auch nicht als „gegangen“ zählt:**
  - *Als gegangen zählen* hieße: Biene B wäre bei 3 s gegangen. Die Aufenthalte würden kürzer gemacht, als sie sind. Das ist der naive Fehler (18 % statt 92 % auf Val).
  - *Weglassen* ist auch falsch, weil gerade lange Aufenthalte öfter abreißen. Würde man sie streichen, blieben vor allem die kurzen übrig.
  - Mit S(t) zählt die Biene genau mit dem, was man über sie weiß.
- **Dieselbe Idee wie bei Kaplan–Meier:** Auch dort zählt eine zensierte Biene bis zu ihrem Abriss als „noch da“ und verschwindet danach still aus der Risikomenge, ohne als Ende zu zählen. Kaplan–Meier tut das ohne Modell, der Fit mit einem Zwei-Prozess-Modell.

*Zum Merken:* „Bei einem gesehenen Ende frage ich: Wie wahrscheinlich ist es, genau dann zu gehen? Bei einem Abriss frage ich nur: Wie wahrscheinlich ist es, mindestens so lange zu bleiben?“

*Vereinfacht:* Gerechnet mit den gerundeten Werten des Fits (p = 0,235, 1,64 s, 72,2 s). Die Untergrenze von 0,25 s ist dabei weggelassen.
- **τ** ist die Dauer, bei der beide gewichteten Dichten gleich hoch sind (50 : 50); dort ordnet man die wenigsten falsch zu. Tabelle: [01 §5b](01_methode.md).
- **Zwei oder ein Prozess?** Likelihood-Verhältnis LR = 641. Der Standardtest gilt hier nicht, weil das Ein-Prozess-Modell am Rand des Zwei-Prozess-Modells liegt. Deshalb 199-mal aus dem Ein-Prozess-Modell simuliert: Keine Simulation kam an 641 heran, also p ≤ 0,005 (der kleinste Wert, den 199 Simulationen zeigen können).
- **Intervall [2,73–6,94]:** aus dem Cluster-Bootstrap; alle 500 Ziehungen fanden zwei Prozesse.

**Wie kommen 1,6 s und 72 s zustande?**
- **Es sind Mittelwerte, keine Mediane.** Bei einer Exponentialverteilung ist der Median = Mittelwert × ln 2 ≈ 0,69 × Mittelwert. Die Mediane wären also ~1,1 s (Durchgänger) und ~50 s (Verweiler).
- **Bildlich (Log-Überlebenskurve):** Trägt man log S(t) gegen t auf, ist eine Exponentialverteilung eine Gerade mit Steigung −1/Mittelwert. Unsere Kurve ist ein „geknickter Stock“: Am Anfang fällt sie steil, weil die Durchgänger schnell gehen (Steigung ≈ −1/1,6 s). Danach verläuft sie flach, weil nur noch Verweiler da sind (Steigung ≈ −1/72 s). Verlängert man die flache Gerade bis t = 0, trifft sie bei ~0,77: Das ist der Anteil der Verweiler-Sorte.
- **Gerechnet wird aber nicht mit dem Lineal**, sondern per Maximum Likelihood (EM-Algorithmus):
  1. Er rät Startwerte für p und die beiden Mittelwerte.
  2. Er rechnet für jeden Aufenthalt aus, wie wahrscheinlich er von der schnellen oder der langsamen Sorte kommt.
  3. Mit diesen Gewichten schätzt er beide Mittelwerte und p neu.
  4. Das wiederholt er, bis sich nichts mehr ändert.

  Ein gesehenes Ende geht mit seiner Dichte ein, ein zensiertes mit „mindestens so lange“.
- **Gefittet wird ab 0,25 s.** In der Theorie (die Exponentialverteilung hat kein Gedächtnis) ändert die Untergrenze die Mittelwerte nicht. In der Praxis schon, weil die Daten nicht exakt exponentiell sind: τ = 0,9 / 4,4 / 6,8 s bei 0 / 0,25 / 0,5 s. Die Untergrenze ändert außerdem die Zahl der Aufenthalte.
- **Auf welchen Daten:** 3.090 Ankünfte der 2123-Aufnahme ohne Testanteil, davon 844 mit gesehenem Ende.

**Warum so**
- Für ein Flugbrett gibt es keinen Literaturwert.
- Kontrollen von Sammlerinnen dauern 1–5 s und liegen um τ herum. Wach-Bouts dauern 13–40 s (Moore et al. 1987) und liegen klar auf der Verweil-Seite.

**Nachfrage: „Warum 4,5 und nicht 4,37 s?“** Weil die zweite Nachkommastelle nichts bedeutet: Das Intervall reicht von 2,73 bis 6,94 s. Die Rundung auf halbe Sekunden ist dieselbe Gewohnheit wie beim ersten Fit (11,93 → 12 s). 4,5 s lässt sich sagen und merken und täuscht keine Genauigkeit vor, die es nicht gibt. Was sie kostet:
- **Fehlzuordnung:** 6,13 % bei 4,37 s gegen 6,13 % bei 4,5 s. Der Unterschied liegt bei 0,005 Punkten, weil das Kriterium um sein Minimum herum flach ist.
- **Anteil** (Kaplan–Meier, 2123 ohne Testanteil): 77,4 % bei 4,37 s gegen 76,9 % bei 4,5 s, ein halber Punkt und damit tief im Intervall [75–79].
- Ehrlich: Es ist eine Konvention, keine Rechnung. Abgerundet auf 4 s käme 78,2 % heraus; auch das läge im Intervall.

**Nachfrage: „Warum hat τ überhaupt ein Intervall, und warum ist es so breit (2,73–6,94 s)?“**
- **Woher es kommt:** Die 65 Sequenzen (32,5 min, 2123 ohne Testanteil) werden 500-mal mit Zurücklegen gezogen, ganz als 30-s-Blöcke. Jedes Mal wird das Zwei-Prozess-Modell neu gefittet und τ neu bestimmt. Die mittleren 95 % der 500 τ-Werte bilden das Intervall. Es zeigt, wie stark τ schwanken würde, hätte man andere 30-s-Ausschnitte derselben Aufnahme (S.27: jede Schätzung kommt mit Unsicherheit).
- **Warum so breit:** τ hängt fast nur an der **mittleren Dauer der Durchgänger**. Grob gilt τ ≈ 2,6 × diese Dauer (genau: τ = ln(p·72,2 / ((1−p)·1,64)) ÷ (1/1,64 − 1/72,2)). Über die 500 Ziehungen hinweg korreliert τ mit ihr zu 0,98. Genau diese Dauer ist der wackelige Teil des Fits: Sie schwankt zwischen 1,0 und 2,6 s (95 %), die Verweiler-Mischung nur zwischen 72 und 81 %. Kurze Aufenthalte liegen dicht an der Untergrenze von 0,25 s, sind oft Bruchstücke, und die Sequenzen unterscheiden sich in Licht und Gedränge.
- **Was es für den Anteil heißt:** Am unteren Ende (2,73 s) läge der Anteil bei 82 %, am oberen (6,94 s) bei 72 %, bei 4,5 s sind es 77 %. Deshalb zeigst du die ganze Kurve: Wer eine andere Grenze will, liest seinen Anteil direkt ab.
- **Ehrlich dazu:** Das Intervall gilt nur unter den Modellannahmen (zwei Prozesse, Untergrenze 0,25 s, Abriss = zensiert). Ändert man diese, reicht τ von 0,8 bis 20,3 s.
- **Satz:** „Das Intervall ist breit, weil τ an der Dauer der Durchgänger hängt, und die ist der unsicherste Teil des Fits. Darum zeige ich die ganze Kurve und nicht nur eine Zahl.“

**Nachfrage: „Das BIC bevorzugt drei Prozesse. Warum nehmen Sie zwei?“** Drei Prozesse liegen bei 0,47 s / 6,9 s / 132 s. Die 0,47-s-Komponente sind vermutlich kurze Spurstücke, kein Verhalten. Bei Tausenden Aufenthalten belohnt das BIC jede Abweichung von der exakten Exponentialform. Die Frage war vorab festgelegt: Gibt es eine Verweil-Gruppe, und wo beginnt sie? Darauf antwortet das Zwei-Prozess-Modell. Drei Prozesse sind eine Empfindlichkeitsrechnung (Grenze 15 s), und darum zeigst du die ganze Kurve.

**Nachfrage: „Ihre Handdaten zeigen gar keine zwei Prozesse.“** Stimmt: Auf V1 passt ein Prozess (n = 57 Ankünfte, p = 0,61). Der Clip ist gedrängt und mit Urteil ausgewählt, es gibt kaum Durchgänger. Bestätigen kann er τ deshalb nicht.

---

## 7. Die Metriken auf den Clips

**So funktioniert es**
- **Zuordnung:** Ein vorhergesagter Aufenthalt darf zu einem Hand-Aufenthalt gehören, wenn Start und Ende innerhalb von 40 px (1 Bienenlänge) der Handbiene liegen. Unter diesen Paaren maximiert der Ungarische Algorithmus die zeitliche Überlappung (tIoU ≥ 0,1).
- **Klickverzögerung:** Die Hand läuft der Biene ~0,25 s hinterher, daher 15 Bilder Korrektur. Das ändert nichts (±0,01).
- **Ganz verfolgt:** Ein einziger vorhergesagter Aufenthalt deckt ≥ 80 % des Hand-Aufenthalts ab. Das ist die Standardschwelle der Tracking-Literatur (MOT16).
- **F1 verweilen:**
  - Positiv = länger als τ.
  - TP = beide verweilen; FN = Hand verweilt, Modell nicht; FP = Modell verweilt, Hand nicht (oder ein Stück ohne Handbiene).
  - Ein zensierter Hand-Aufenthalt kürzer als τ ist **unentscheidbar** und fällt heraus (V1: 20).
- **Die Raten-Linie 0,48 / 0,45 / 0,40:**
  - Gleiche Spurstücke des Systems, aber jedes Stück heißt „verweilt“. Dann ist der Recall 1 und die Precision = Anteil der verweilenden Handbienen unter allen Stücken. Daraus folgt F1 = 2p/(1+p).
  - p ist nur 32 / 29 / 25 %, weil viele Stücke Bruchstücke ohne eigene Handbiene sind.
- **Anteilsfehler:** Kaplan–Meier S(τ) auf den Ankünften des Systems minus dasselbe auf den Handklicks.

**Warum so**
- **HOTA, IDF1, MOTA** brauchen die Position jeder Biene in jedem Bild. Unsere Wahrheit sind geklickte Aufenthalte. Deshalb Aufenthalts-Metriken.
- **F1 und Anteil zugleich:** F1 prüft das Urteil pro Biene, der Anteil die Zahl für den Imker (S.44: auch die Systemausgabe bewerten).

**Nachfrage: „Fast alle Ihrer Handbienen verweilen. Wer bei jeder Biene ‚verweilt‘ sagt, ist doch besser als Ihr System?“** *(die gefährlichste Frage zu Folie 3)*
Ja, auf diesen Clips stimmt das. Von den entscheidbaren Handbienen verweilen 97 / 97 / 90 % (Val / Test 2123 / Test 2125). Ein konstantes „verweilt“ hätte dort F1 0,99 / 0,99 / 0,94, mein System 0,69 / 0,66 / 0,76.
- **Warum die Clips so sind:** Sie sind dicht und mit Urteil ausgewählt (Test 2123 wegen vieler lang besetzter Plätze). Kurze, zensierte Aufenthalte sind unentscheidbar und fallen heraus. Übrig bleiben fast nur Verweiler.
- **Was mein Raten-Strich (0,48 / 0,45 / 0,40) misst:** Er nimmt die Spurstücke des Systems und sagt bei jedem „verweilt“. Er zeigt, dass die gemessene Dauer auf diesen Stücken Information trägt. Er ist **kein** Vergleich mit einem konstanten Tipp auf die Bienen. Die Stücke enthalten viele Bruchstücke, deshalb ist dort p nur 25–32 %.
- **Was daraus folgt:** Als Einzelurteil pro Biene ist das System auf diesen dichten Clips einer Konstante unterlegen. Sein Wert liegt woanders: im Anteil über die Zeit, der ohne Messung unbekannt wäre, in der Verteilung der Dauern und darin, dass es auf jedem Video läuft. Beim Anteil liegt es auf den Clips ähnlich nah wie ein guter fester Tipp (8 gegen 9 Punkte), aber den festen Tipp gibt es nur, wenn man vorher von Hand geklickt hat.
- **Welches „Raten“? Vier Varianten, F1 verweilen (Val / Test 2123 / Test 2125):**

| Variante | was sie tut | F1 |
|---|---|---|
| **Raten-Strich auf der Folie** | die Spurstücke des Systems, jedes heißt „verweilt“ | 0,48 / 0,45 / 0,40 |
| Münzwurf auf den Handbienen | jede Biene 50 : 50 | 0,66 / 0,66 / 0,64 |
| **System** | gemessene Dauer > 4,5 s | **0,69 / 0,66 / 0,76** |
| Zufall mit der richtigen Rate | jede Biene mit 97 / 97 / 90 % „verweilt“ | 0,97 / 0,97 / 0,90 |
| konstant „verweilt“ auf den Handbienen | jede Biene „verweilt“ | 0,99 / 0,99 / 0,94 |

  Zufall ist also nicht automatisch schlechter. Ein Münzwurf ist etwa gleich gut wie das System (Test 2125: das System klar besser). Wer die Rate kennt, ist besser. Das liegt daran, dass auf diesen Clips fast jede entscheidbare Biene verweilt. F1 belohnt dann, einfach immer „ja“ zu sagen.
- **Und beim Anteil?** „Zufall“ gibt es dort nicht im Sinn einer Münze, denn der Anteil ist eine Zahl pro Clip, kein Urteil pro Biene. Der passende Vergleich ist die naive Methode auf denselben Spurstücken: Jedes Spurende zählt als Weggehen, ohne Zensur. Sie ergibt **37 / 38 / 29 %** statt 92 / 92 / 75 % von Hand (Fehler −55 / −54 / −46 Punkte); das Modell liegt −9 / −14 / +3 daneben. Auf der Folie ist das der graue Strich rechts. Er zeigt den Wert der Methode: Die Zensur macht den Anteil (S.30: einfache Baseline zuerst).
- **Sag nicht** „klar besser als Raten“, sondern: „über Raten auf den eigenen Spurstücken; auf diesen dichten Clips wäre ein konstantes ‚verweilt‘ besser“.

---

## 8. Test, Ehrlichkeit, Generalisierung

**Wie es war**
1. Detektor und Tracker wurden am 25.11. eingefroren. Der erste Test lief einmal, ein Protokoll im Repo hält jeden Zugriff fest.
2. Am 30.11. kam die Prüfung der Zensur. Das alte Flugloch-Band (0,63 Bienenlängen) war nie an echten Eingängen geeicht und zählte Abrisse als Eingänge. Das drückte 2123 nach unten und schob 2125 nach oben.
3. Die Regel wurde aus Handklicks auf Val und Training neu gebaut und τ ohne Testdaten neu gefittet.
4. Die Testclips wurden mit der fertigen Regel neu bewertet. **Das ist kein blinder Test mehr**, und genau so sagst du es (Frage 19, K4).

**Was die Zahlen hergeben**
- **Finden:** Es überträgt sich auf die neue Aufnahme (0,98 → 0,97), die Baseline nicht.
- **Urteil pro Biene:** über der Raten-Linie auf den eigenen Spurstücken, aber unter einem konstanten „verweilt“ auf den Handbienen (siehe §7).
- **Anteil:**
  - In 2123 unterschätzt das System den Anteil (−14 [−24, −3]).
  - In 2125 liegt es nah dran (+3), aber auf einem einzigen 60-s-Clip.
- **Generalisierung = die Lücke 2123 gegen 2125.** Sie beruht auf einem einzigen neuen Aufbau und ist keine Aussage über andere Stöcke (S.28).

**Nachfrage: „Warum ist Test 2125 besser als Val?“** Der Clip ist weniger dicht (Median 30 statt 66 Bienen pro Bild). Warum genau, ist nicht getestet; ganz verfolgt ist dort sogar etwas seltener (37 gegen 40 %). Ein Clip ist kein Beleg, dass 2125 leichter ist.

---

## 9. Die vier Anforderungen der Vorlesung (S.60), kurz

- **Zuverlässigkeit:** Finden ja. Verfolgen in Trauben nein (26 % der oft verdeckten Bienen ganz verfolgt, n = 23, Intervall 9–43 %). Der Anteil hat einen gemessenen Fehler von bis zu 14 Punkten.
- **Skalierbarkeit:** Der Detektor braucht 0,1 s pro Bild auf der Mac-CPU, bei 60 Bildern/s also etwa 6 s Rechenzeit pro Videosekunde. Für viele Stunden Video wäre schnellere Hardware nötig; gemessen habe ich das nicht. Mehr Stöcke brauchen eine Eichung pro Aufbau: ROI, Bienenlänge und Flugloch-Band.
- **Wartbarkeit:** nummerierte Skripte mit `--help`, versionierte ROI, Split und Richtlinie, alle Entscheidungen protokolliert.
- **Anpassbarkeit:** Neue Aufnahmen brauchen ein Polygon und eine Bienenlänge. Neu trainiert wird erst, wenn der Detektor nachlässt.

---

## 10. Was du beigetragen hast (Typen der Vorlesung, S.15)

- **Datenaufbereitung:** fester Decoder für die Bilder, versionierter Split und versionierte ROI, Konverter.
- **Labelrichtlinie** (v1.2) mit Ignore-Regionen, dazu der Selbst-Check.
- **Eigene Werkzeuge:**
  - Klick-Werkzeug für Aufenthalte
  - Scorer auf Aufenthaltsebene
  - Renderer mit Zählerkarte
  - Prüfung der Zensur
- **Dienst:** aus einem Video werden Anteil, Verteilung und 5-min-Fenster.

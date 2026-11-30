# 05 – Literaturkarte: übernommen, inspiriert, Alternativen, andere Bereiche

Primärquellen. ✔ = bibliografische Angaben geprüft (Crossref, Verlags- oder Konferenzseite, arXiv). Was wir aus jeder Quelle **genommen** haben, steht daneben. Die sieben Kernquellen zum Bienenverhalten wurden im Volltext gelesen ([research_lingering.md §7](../research/research_lingering.md)).

## 1. Biologie und Motivation (Intro, Folie 1)
| Quelle | was wir übernommen haben |
|---|---|
| Sledevič, Serackis, Matuzevičius, Plonis & Vdoviak (2025). Visual recognition of honeybee behavior patterns at the hive entrance. *PLOS ONE* 20(2):e0318401 ✔ | nächstliegende Arbeit (YOLOv8 + Tracking am Flugbrett); Flugbrett als Fenster ins Volk; Durchgänger < 1 s; Zone als Polygon; Fächeln, Waschbrett, Abwehr |
| Rodriguez et al. (2022). Automated video monitoring of unmarked and marked honey bees at the hive entrance. *Front Comput Sci* 3:769338 ✔ | die **Lücke** (zählen Ein-/Ausflüge, nicht Dauer); Fragmentierung und ID-Wechsel am Flugloch; MT als Metrik; ausfliegende Bienen bleiben länger und reißen öfter |
| Moore, Breed & Moor (1987). The guard honey bee. *Anim Behav* 35:1159–1167 ✔ | Wächter-Bouts meist < 1 min (Mittel 13–40 s): Wachdienst dauert länger als unser τ = 4,5 s, also landet er sicher bei „verweilt“ |
| Nouvian, Reinhard & Giurfa (2016). The defensive response of the honeybee. *J Exp Biol* 219:3505–3517 ✔ | Wächterzahl ↔ Verteidigung; Inspektionen 1–5 s, manchmal ≥ 30 s |
| Couvillon et al. (2008). En garde. *Anim Behav* 76:1653–1658 ✔ | Wache reagiert binnen 15 min auf ausgelöste Räuberei → 5-min-Fenster (Frage 121) |

## 2. Methoden, die wir direkt übernommen haben (Method, Folie 2)
| Schritt | Quelle | was genau |
|---|---|---|
| Detektor | Redmon et al. (2016), You Only Look Once, *CVPR* · Ultralytics YOLO26 (Docs, arXiv 2606.03748) | einstufige Detektion; das Modell selbst |
| Masken | Bolya et al. (2019), YOLACT, *ICCV* | Prototypen + Koeffizienten |
| Labelwerkzeug | Ravi et al. (2024), SAM 2 (Meta) | Klick → Maske |
| Tracker | Bewley et al. (2016), SORT, *ICIP*; Zhang et al. (2022), ByteTrack, *ECCV*; Kalman (1960); Kuhn (1955), ungarische Methode | P1 |
| Metrik Tracking | Li, Huang & Nevatia (2009), *CVPR* (MT/ML); Milan et al. (2016), MOT16 | mostly tracked |
| Survival | Kaplan & Meier (1958), *JASA* 53:457–481 ✔ | S(t) mit Zensierung |
| Zwei Prozesse, τ | Sibly, Nott & Fletcher (1990), *Anim Behav* 39:63–69 ✔; Slater & Lester (1982), *Behaviour* 79:153–161 ✔; Langton, Collett & Sibly (1995), *Behaviour* 132:781–799 ✔ | Mischung zweier Exponentialverteilungen, Kriterium τ, Maximum Likelihood |
| Test der Prozesszahl | McLachlan (1987), *Applied Statistics* 36:318–324 ✔ | Bootstrap des Likelihood-Ratio |
| Bootstrap | Efron (1979), *Ann Stat* 7:1–26; Efron (1981), Censored data and the bootstrap, *JASA* 76:312–319 ✔ | Intervalle, zensiertes Neuziehen |
| Restricted Mean | Royston & Parmar (2013), *BMC Med Res Methodol* 13:152 | mittlere Dauer bis 30 s |
| Seeds | Picard (2021), arXiv 2109.08203 (Vorlesung) | ≥ 2 Seeds, keine Gewinne unter der Seed-Streuung |

## 3. Was uns inspiriert hat (und wie weit es trägt)
| Quelle | Idee | bei uns |
|---|---|---|
| Bozek et al. (2018), Pixel personality for dense object tracking in a 2D honeybee hive, arXiv 1812.11797 ✔ | Identität aus Aussehen im dichten Stock; MT 46 % über 5 min, 71–74 % über 2 min | unser Ziel 75 % MT in dieser Größenordnung; erreicht 40 % (Val) |
| Bozek et al. (2021), Markerless tracking of an entire honey bee colony, *Nat Commun* 12:1733 ✔ | Triplet-Netz auf **validierten** Spuren, ~79 % der Spuren über 5 min | Identitätsnetz; Lehre: braucht saubere Labels → Train-Tracks |
| Karaev et al. (2024), CoTracker3, arXiv 2410.11831 | Punkte gemeinsam verfolgen, auch durch Verdeckung | probiert, gleichauf/schlechter |
| Settles (2009), Active Learning Literature Survey, TR 1648, Univ. Wisconsin–Madison ✔ | fragen, wo das Modell unsicher ist | Ja/Nein-Werkzeug `36h` |
| Sun et al. (2022), DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion, *CVPR* ✔ | Benchmark genau für **gleich aussehende** Objekte mit unregelmäßiger Bewegung; Tracker brechen dort ein, Aussehen hilft wenig | bestätigt unseren Befund: bei gleich aussehenden Objekten liegt die Last auf Zuordnung und Bewegung, nicht auf Aussehen |

## 4. Alternativen, die man noch nehmen könnte (Discussion, „Was anders machen?“)
| Ansatz | Quelle | was es bringen könnte | warum nicht bei uns |
|---|---|---|---|
| **Amodale Segmentierung** (auch den verdeckten Teil vorhersagen) | Qi et al. (2019), Amodal Instance Segmentation with KINS Dataset, *CVPR* ✔ | eine Biene unter einer anderen bleibt als Objekt erhalten | braucht amodale Labels (geschätzte verdeckte Umrisse), die wir nicht haben |
| **Graphbasiertes Offline-Tracking** (alle Detektionen eines Clips als Graph, gelernt gelöst) | Brasó & Leal-Taixé (2020), Learning a Neural Solver for Multiple Object Tracking, *CVPR* ✔ | global statt Bild für Bild | braucht Trainingsspuren mit Bild-für-Bild-Wahrheit; unser Stitching ist eine einfache Form davon |
| Ende-zu-Ende-Tracker (Transformer) | z. B. MOTR (Zeng et al. 2022, *ECCV*) | Detektion und Zuordnung zusammen gelernt | dito, viele gelabelte Videos nötig |
| Identität über lange Zeit, unmarkiert | Romero-Ferrero et al. (2019), idtracker.ai, *Nat Methods* 16:179–182 ✔; Walter & Couzin (2021), TRex, *eLife* 10:e64000 ✔ | > 99 % korrekte Identitäten bei bis zu ~100 Tieren | Labor: kontrollierter Hintergrund, Tiere größer, selten übereinander; idtracker.ai hat ein eigenes Netz, das Berührungen/Kreuzungen erkennt |
| **Markierte Bienen** als Wahrheit oder fürs Tracking | Crall et al. (2015), BEEtag, *PLOS ONE* 10:e0136487 ✔; Boenisch et al. (2018), Tracking all members of a honey bee colony over their lifetime, *Front Robot AI* 5:35 ✔ | eindeutige ID → Aufenthalt per Ereignis-Logging, Wahrheit ohne Verfolgen | Datensatz ist unmarkiert; wäre die beste Wahrheit für einen nächsten Versuch |
| **Sensoren an Bienen (RFID)** | z. B. Schneider, Tautz, Grünewald & Fuchs (2012), RFID tracking of sublethal effects of two neonicotinoid insecticides on the foraging behavior of *Apis mellifera*, *PLOS ONE* 7:e30023 ✔ | Ein-/Ausflugzeiten jeder markierten Biene am Flugloch | misst Durchgang durch das Lesegerät, nicht die Zeit auf dem Brett; wäre aber eine unabhängige Wahrheit für „ins Loch“ |
| Stereo/3D am Flugloch | Chiron, Gomez-Krämer & Ménard (2013), Detecting and tracking honeybees in 3D at the beehive entrance using stereo vision, *EURASIP J Image Video Process* 2013:59 ✔ | Tiefe trennt Fliegende von Sitzenden und Überlagerungen | andere Kamera nötig |
| Ohne Tracking: Bewegung zählen | Kulyukin & Mukherjee (2019), Counting bee motions with motion detection and image classification, *Appl Sci* 9:3743 ✔ | Verkehr ohne Identität | keine Dauer pro Biene |
| Ohne Tracking: Littles Gesetz L = λW | Little (1961), *Oper Res* 9:383–387 ✔ | mittlere Dauer = mittlere Zahl auf dem Brett / Ankunftsrate | nur ein Mittelwert, kein Anteil über τ; die Ankunftsrate braucht wieder Tracking ([qa_prep §4](../archive/presentation_bis_2026-11-30/qa_prep.md)) |

## 5. Ähnliche Probleme in anderen Bereichen (Smart-Punkt)
| Bereich | Quelle | Parallele zu uns |
|---|---|---|
| **Zellen unter dem Mikroskop** | Ulman et al. (2017), An objective comparison of cell-tracking algorithms, *Nat Methods* 14:1141–1152 ✔ | viele gleich aussehende Objekte, Berührung, Teilung; Ergebnis der Challenge: **Methoden mit globalem räumlich-zeitlichem Kontext** schnitten besser ab (bei uns: das globale Offline-Stitching) |
| **Fische, Fliegen, Ameisen im Labor** | Romero-Ferrero et al. 2019; Walter & Couzin 2021 | unmarkierte, gleich aussehende Tiere; Identität durch gelerntes Aussehen |
| **Insekten im Feld** | Bjerge, Mann & Høye (2022), Real-time insect tracking and monitoring with computer vision and deep learning, *Remote Sens Ecol Conserv* 8:315–327 ✔ | misst **Verweilzeit von Bestäubern an Blüten** per Detektor + Tracker, auch für Honigbienen, über eine Saison: dieselbe Größe wie bei uns, anderer Ort |
| **Menschen beim Gruppentanz** | Sun et al. 2022 (DanceTrack) | gleiche Kleidung = gleiches Aussehen, viel Verdeckung: Tracker brechen ein wie bei uns |
| **Verweildauer auf Webseiten** | Liu, White & Dumais (2010), Understanding web browsing behaviors through Weibull analysis of dwell time, *SIGIR*, 379–386 ✔ | dieselbe Statistik: Verlassen einer Seite als „Ausfall“, Survival-Analyse der Verweildauer; Lehre: andere Verteilungsformen (Weibull) als Alternative zur Exponentialmischung |
| **Warteschlangen, Kunden im Laden** | Little (1961) | Verweildauer = Bestand / Durchsatz |
| **Verhaltensbiologie (Bouts)** | Sibly et al. 1990; Langton et al. 1995 | genau unsere τ-Methode: Fressen, Trinken, Putzen in Bouts teilen |

> **Sprechsatz (Smart-Punkt):** Unser Problem gibt es überall, wo viele gleich aussehende Objekte sich berühren: Zellen, Fische, Tänzer. Die Literatur sagt dasselbe wie unsere Diagnose – Aussehen hilft wenig, globaler Kontext und bessere Daten helfen. Und die Statistik der Verweildauer kommt aus der Verhaltensbiologie und wird auch für Webseiten benutzt.


## 6. Steckbriefe: was in den Papern steht
Zum Aufklappen, je Paper: Frage, Methode, die Zahlen, die wir zitieren, und was wir übernommen oder verworfen haben. Quellen der Zahlen: [research_lingering.md](../research/research_lingering.md) (Kernquellen im Volltext gelesen), [research_training.md](../research/research_training.md) und die Recherche vom 27.11. ([Bericht](../research/deep_research/reports/Lost%20bee%20tracks%20under%20occlusion.md), dort mit Links auf jede Primärquelle). Was aus Abstracts oder aus der Recherche stammt, ist so markiert; zitiere es nur mit dieser Aussage.

### 6.1 Bienen und Flugbrett (Intro)
<details class="deep"><summary>Sledevič et al. (2025) – Verhalten am Flugloch erkennen, *PLOS ONE*</summary>

**Frage:** Welche Verhaltensmuster zeigen Bienen am Flugloch, automatisch erkannt? **Aufbau:** Kamera 30 cm über dem Brett, 50 Bilder/s, 1920 × 1080; YOLOv8 + Tracking; Zone als Polygon von Hand pro Video. **Regeln (Tab. 1):** Sammlerin V > 100 px/s, T > 0,1 s; Fächeln < 10 px Bewegung über > 1 s; Waschbrett V < 60 px/s, Nulldurchgänge > 2 Hz, T > 2 s; Abwehr T > 1 s im Radius ≤ 2 Bienenlängen. **Zahlen:** Sammlerinnen laufen 100–300 px/s und bleiben **im Mittel < 1 s** in der Zone. Trackervergleich: aussehensbasierte Tracker bringen höchstens **+0,04 IDF1** gegenüber ByteTrack. **Bei uns:** nächstliegende Arbeit, Motivation (Flugbrett = Fenster ins Volk), Polygon-ROI. **Unterschied:** sie klassifizieren *Verhalten*, wir messen *Dauer*.

</details>
<details class="deep"><summary>Rodriguez et al. (2022) – unmarkierte und markierte Bienen am Flugloch, *Front. Comput. Sci.*</summary>

**Frage:** Ein- und Ausflüge automatisch zählen, mit und ohne Markierung. **Methode:** Detektion + Tracking; jede Spur nach Start und Ende relativ zu zwei Referenzlinien typisiert (kreuzt = rein/raus, Start und Ende in der Mitte = „walking“); Spuren < 5 Bilder verworfen; eine dritte Klasse „noise“ statt Raten. **Zahlen:** In 60 s Video verursachten 20 verpasste Detektionen 10 Fragmentierungen und 12 ID-Wechsel. Ausfliegende Bienen (bleiben länger auf der Rampe) landeten öfter in „noise“: **14 von 102 vs. 4 von 106**. **Bei uns:** die **Lücke** (niemand misst Dauer), Beleg, dass lange Aufenthalte öfter reißen (→ Zensierung, D5), MT und Fragmentierung als Metriken.

</details>
<details class="deep"><summary>Moore, Breed & Moor (1987) – der Wächter, *Anim. Behav.*</summary>

**Kern:** Wächter patrouillieren und begrüßen landende Bienen (1–3 s Fühlerkontakt); Haltung: Vorderbeine gehoben, Fühler vorne. **Zahlen:** mittlere Bout-Länge am ersten Wachtag 0,22 ± 0,05 min (Bienen mit 1 Wachtag, N = 153) bis 0,67 ± 0,14 min (3 Tage, N = 17), **die meisten Bouts < 1 min**; ein Bout endet, wenn der Wächter ins Volk geht oder zu Fächlerinnen wechselt. **Bei uns:** Größenordnung für τ (Wächter bleiben Sekunden bis eine Minute, nicht Stunden) und Grund, warum eine Biene mehrere Aufenthalte haben kann.

</details>
<details class="deep"><summary>Nouvian, Reinhard & Giurfa (2016) – die Verteidigung der Honigbiene, *J. Exp. Biol.* (Review)</summary>

**Kern:** Nur ~10–15 % der Arbeiterinnen werden je Wächterin, meist 2–3 Wochen alt. Wächterzahl hängt mit der Verteidigungsreaktion zusammen. Inspektionen ankommender Bienen dauern meist **1–5 s**, manchmal **≥ 30 s**; die meisten Inspizierten halten gar nicht an. **Bei uns:** Motivation (wer bleibt, hat einen Grund) und die Überlappung der Zeitskalen um 10–60 s.

</details>
<details class="deep"><summary>Couvillon et al. (2008) – En garde, *Anim. Behav.*</summary>

**Kern:** Räuberei ausgelöst (Zuckerlösung am Eingang eines Nachbarvolks, dessen Sammlerinnen dann die Testvölker absuchen). **Binnen 15 min** reagiert die Wache: weniger Bienen werden eingelassen (eigene 74 → 52 %, fremde 59 → 30 %), mehr Wächterinnen auf der ~20 × 10 cm-Plattform (1,9 → 2,3, Mittel über die Zeit danach), Kämpfe pro Wächterin etwa verzehnfacht. Aufbau: Frage 121. **Bei uns:** Begründung für Fenster < 15 min (5-min-Fenster) und dafür, dass ein Anteil sich schnell ändern *kann*.

</details>

### 6.2 Finden: Detektion und Segmentierung (Method)
<details class="deep"><summary>Redmon et al. (2016) – You Only Look Once, *CVPR*</summary>

**Kern:** Detektion als **eine** Regression: Bild in ein Raster teilen, jede Zelle sagt Boxen und Klassen direkt vorher, ein Netz, ein Durchlauf. Damals 45 Bilder/s bei Echtzeit-Genauigkeit; Schwäche der ersten Version: kleine, dicht stehende Objekte (eine Zelle, wenige Boxen). Seitdem: Ankerboxen, Mehrskalen (P3–P5), ankerfrei, und die Ultralytics-Linie v8 → 11 → 26. **Bei uns:** das Modell; P3 (Stride 8) löst die kleine-Objekte-Schwäche der ersten Version.

</details>
<details class="deep"><summary>Bolya et al. (2019) – YOLACT, *ICCV*</summary>

**Kern:** Echtzeit-Instanzsegmentierung, indem die Aufgabe geteilt wird: (1) ein Zweig macht **k Prototyp-Masken** fürs ganze Bild, (2) der Detektionskopf sagt pro Objekt **k Koeffizienten**; Maske = Sigmoid der Linearkombination, auf die Box zugeschnitten. **Zahl:** 29,8 Masken-AP auf COCO bei 33,5 Bildern/s (ResNet-101) – damals viel schneller als Mask R-CNN. **Bei uns:** genau so entstehen unsere Masken (32 Prototypen, Stride 4).

</details>
<details class="deep"><summary>He et al. (2017) – Mask R-CNN, *ICCV*</summary>

**Kern:** Zweistufig: Region Proposal Network → RoIAlign (genaues Ausschneiden ohne Rundung) → pro Region Klasse, Box und eine 28 × 28-Maske. Lange der Standard für Instanzsegmentierung. **Bei uns:** nicht verwendet; Referenz für „zweistufig = genauer pro Objekt, aber langsamer“.

</details>
<details class="deep"><summary>Kirillov et al. (2023) SAM; Ravi et al. (2024) SAM 2; Meta (2025) SAM 3</summary>

**SAM:** promptbare Segmentierung, Bild-Encoder (ViT) + Prompt-Encoder + leichter Masken-Decoder; drei Maskenvorschläge pro Klick; SA-1B mit 11 Mio. Bildern und 1,1 Mrd. Masken. **SAM 2:** Hiera-Encoder + Speicherbank → Objekte durch Videos verfolgen. **SAM 3:** Begriff statt Klick („bee“) → alle Instanzen. **Bei uns:** SAM 2.1 als Labelwerkzeug (nur Train), SAM 3 zero-shot getestet (AP50 0,958, 1,6 s/Bild). Recherche 27.11.: SAM 2.1-small braucht schon für **ein** Objekt ~331 ms/Bild auf einem M2 Max; 90 Bienen pro Bild = über Nacht pro Clip.

</details>
<details class="deep"><summary>Wang et al. (2024) – YOLOv10 (NMS-freies Training)</summary>

**Kern:** „consistent dual assignments“: ein one-to-many-Kopf (reiches Lernsignal) und ein one-to-one-Kopf (kein NMS nötig) werden gemeinsam trainiert, im Einsatz nur der one-to-one. **Bei uns:** YOLO26 übernimmt die Idee; auf V1 erzeugte der NMS-freie Kopf bei dicht sitzenden Bienen Duplikate → wir bleiben bei NMS 0,7.

</details>
<details class="deep"><summary>Ghiasi et al. (2021) – Simple Copy-Paste, *CVPR* (aus der Recherche, nicht umgesetzt)</summary>

**Kern:** Objekte mit ihren Masken aus einem Bild ausschneiden und zufällig in andere kleben; ganz verdeckte Originale werden aus den Labels entfernt, teilweise verdeckte bekommen ihre sichtbare Restmaske. **Zahl:** +6,9 Box-AP bei 10 % von COCO (wenige Daten = größter Gewinn). **Für uns:** synthetische Biene-auf-Biene-Überlagerungen aus Train-Polygonen – der einzige Detektor-Ansatz, der die Trainingsursache angeht. Grenze: Eine zu 100 % verdeckte Biene bleibt unsichtbar.

</details>
<details class="deep"><summary>Ke et al. (2021) BCNet; Chu et al. (2020) CrowdDet; Chen et al. (2020) MEGA (aus der Recherche, verworfen)</summary>

**BCNet:** zwei Ebenen pro Region (Verdeckendes / Verdecktes); COCO-Masken-AP 33,45 → 34,61, auf verdeckten Objekten 29,67 → 31,71; braucht zweistufige Vorschläge. **CrowdDet:** zwei Instanzen pro Vorschlag; +4,9 AP auf CrowdHuman zweistufig, nur **+0,7** einstufig (YOLO-Familie). **MEGA:** Merkmale über mehrere Bilder sammeln; ImageNet VID 75,4 → 82,9 mAP – hilft Objekten, die in *Nachbarbildern* sichtbar sind. **Warum nicht für uns:** Alle setzen voraus, dass vom verdeckten Objekt etwas zu sehen ist.

</details>

### 6.3 Verfolgen: Tracking (Method)
<details class="deep"><summary>Kalman (1960); Kuhn (1955); Bewley et al. (2016) SORT, *ICIP*</summary>

**Kalman:** rekursiver optimaler Schätzer für lineare Systeme mit Gauß-Rauschen (Vorhersage + Update). **Kuhn:** ungarische Methode, optimale Zuordnung in polynomieller Zeit. **SORT:** beides kombiniert, IoU als Kosten, absichtlich einfach – lief mit 260 Bildern/s und war trotzdem nahe am damaligen Stand der Technik; These: „die Detektionsqualität ist der größte Hebel“. **Bei uns:** das Gerüst jedes getesteten Trackers.

</details>
<details class="deep"><summary>Wojke, Bewley & Paulus (2017) – DeepSORT, *ICIP*</summary>

**Kern:** SORT + Aussehensvektor (CNN, auf Personen-Wiedererkennung trainiert); Kosten aus Mahalanobis-Abstand (mit Chi-Quadrat-Tor) und Kosinus-Abstand; Matching-Kaskade nach Alter der Spur. Weniger ID-Wechsel bei Fußgängern, die kurz verdeckt sind. **Bei uns:** Idee hinter A3 (Aussehen als Veto); kein Gewinn, weil die verdeckte Biene keine Detektion hat.

</details>
<details class="deep"><summary>Zhang et al. (2022) – ByteTrack, *ECCV*</summary>

**Kern:** „Associating every detection box“: unsichere Detektionen in einer zweiten Runde nur gegen übrig gebliebene Spuren zuordnen, nie Spuren aus ihnen starten. **Zahlen:** MOT17 MOTA 80,3, IDF1 77,3, HOTA 63,1, ~30 Bilder/s. **Bei uns:** P1. Schwellen und Puffer: Frage 40.

</details>
<details class="deep"><summary>Cao et al. (2023) OC-SORT, *CVPR*; Aharon et al. (2022) BoT-SORT; Maggiolino et al. (2023) Deep OC-SORT</summary>

**OC-SORT:** Verdeckte Strecke nachträglich neu rechnen, Bewegungsrichtung in den Kosten, letzte Beobachtung zum Wiederfinden. **BoT-SORT:** Kamerabewegung ausgleichen, Kalman auf Breite/Höhe, IoU und Aussehen per Minimum fusioniert. **Deep OC-SORT:** OC-SORT + adaptives Aussehen. **Bei uns:** alle getestet, keiner besser als ByteTrack ([02, B5](01_methode.md)).

</details>
<details class="deep"><summary>Sun et al. (2022) – DanceTrack, *CVPR*</summary>

**Kern:** Benchmark mit Tänzern in gleicher Kleidung: gleiches Aussehen, unregelmäßige Bewegung, viel Verdeckung. Befund: Tracker, die auf Fußgängerdaten glänzen, brechen ein; Aussehen hilft wenig, Zuordnung und Bewegung entscheiden. **Recherche 27.11.:** Auf DanceTrack erreicht MOTRv2 HOTA 69,9 gegen ByteTrack 47,7 (Zuordnung AssA 59,0 vs. 32,1), aber mit ~42.000 voll annotierten Trainingsbildern und 8 GPUs; SAM2MOT hält zero-shot HOTA 75,8 und nennt Tempo und schwaches Langzeitgedächtnis als Grenzen. **Bei uns:** bestätigt die Diagnose; die Gewinner brauchen Daten, die wir nicht haben.

</details>
<details class="deep"><summary>Karaev et al. (2023/2024) – CoTracker, CoTracker3</summary>

**Kern:** viele Punkte gemeinsam mit einem Transformer verfolgen (Attention über Zeit und über Punkte); CoTracker3 vereinfacht die Architektur und trainiert mit Pseudo-Labels auf echten Videos. Schätzt kurz verdeckte Punkte aus Nachbarpunkten. **Bei uns:** zweimal probiert; Bewegung hervorragend (1,7 px), aber die Identität springt bei Verdeckung auf die obere Biene.

</details>
<details class="deep"><summary>Li, Huang & Nevatia (2009); Milan et al. (2016) MOT16; Ristani et al. (2016) IDF1; Luiten et al. (2021) HOTA; Bernardin & Stiefelhagen (2008) MOTA</summary>

**MT/ML** (Li et al.): Anteil der wahren Spuren, die zu ≥ 80 % (mostly tracked) bzw. < 20 % (mostly lost) abgedeckt sind – in MOT16 standardisiert. **MOTA:** 1 − (Fehlende + Fehlalarme + ID-Wechsel)/Objekte. **IDF1:** F1 der richtigen Identität über das ganze Video. **HOTA:** √(Detektionsgüte · Zuordnungsgüte). **Bei uns:** MT/ML, weil die anderen drei die Wahrheit in jedem Bild brauchen (Entscheidung 79).

</details>

### 6.4 Bienen-Tracking im Stock (Vergleichsmaßstab)
<details class="deep"><summary>Bozek et al. (2018) – Pixel personality, arXiv 1812.11797; Bozek et al. (2018) CVPR</summary>

**Kern:** dichte Bienen im Beobachtungsstock, 10 Bilder/s; Identität aus Aussehen mit einem auf Spurstücken nachtrainierten Inception-V3-Klassifikator. **Zahlen:** mostly tracked (≥ 80 % der Lebensdauer) **46 % über 5 min**, 74 % / 71 % über 2 min. Das CVPR-Paper derselben Gruppe fand, dass Rekurrenz (Video statt Einzelbild) die Detektion nicht verbessert (~96 % richtige Detektionen so oder so), nur den Orientierungsfehler halbiert. **Bei uns:** Maßstab für das Ziel 75 % MT.

</details>
<details class="deep"><summary>Bozek et al. (2021) – Markerless tracking of an entire honey bee colony, *Nat. Commun.* 12:1733</summary>

**Kern:** ganze Kolonie ohne Marken; CNN mit **Triplet-Loss** auf validierten Spuren; Lücken-Toleranz je nach Ort (1 s am Eingang, 3 s auf der Wabe, 10 s für Bienen in Zellen). **Zahl:** „recovering ~79 % of bee trajectories … over 5 min“. **Bedingungen:** Infrarotlicht, eine Bienenschicht hinter Glas, etwa doppelt so viele Pixel pro Biene wie bei uns, 10 Bilder/s, ~1 h Rechenzeit auf 4 GPUs pro 5-min-Clip. **Bei uns:** Vorbild fürs Identitätsnetz; unser Netz kam auf AUC 0,80–0,83 über 0,5–2 s. 44 % (Val) und 30–36 % (Test) bei ~90 Bienen mit Stapeln am Schlitz sind in diesem Licht kein Zeichen einer schlecht gebauten Pipeline.

</details>
<details class="deep"><summary>Meyers et al. (2023), arXiv 2311.07407 – Bienen-Wiedererkennung (aus der Recherche)</summary>

**Kern:** Fast perfekte Wiedererkennung einzelner Bienen – aber mit **150 × 200-px-Ausschnitten farbmarkierter Thoraxe**, ausgerichtet; unmarkierte Hinterleiber nur „vielversprechend“. **Für uns:** Unsere Ausschnitte (64 × 32 px) haben ~1/15 dieser Pixel. Darum hat Wiedererkennung über eine Verdeckung hinweg kaum Signal.

</details>

### 6.5 Trennen: Statistik der Verweildauer (Method)
<details class="deep"><summary>Kaplan & Meier (1958) – Nonparametric estimation from incomplete observations, *JASA*</summary>

**Kern:** Überlebenskurve aus Beobachtungen, von denen einige „verloren“ gehen (zensiert), als Produkt bedingter Überlebenswahrscheinlichkeiten. **Wichtig für uns aus dem Text:** (1) Annahme: Lebensdauer unabhängig vom Verlustzeitpunkt („deserves careful scrutiny“); (2) Start muss beobachtet sein; später Eintritt nur, wenn das Alter bekannt ist (§ „truncated on the left“); (3) Abhängigkeit lässt sich aus Zeiten und Labels allein **nicht testen** (§3.2) – man braucht eine Hilfsgröße; (4) ist die längste Beobachtung zensiert, ist der Mittelwert undefiniert → Mittel bis L berichten (§2.3). **Bei uns:** D4, D5 und der Restricted Mean folgen direkt daraus.

</details>
<details class="deep"><summary>Sibly, Nott & Fletcher (1990) – Splitting behaviour into bouts, *Anim. Behav.*</summary>

**Kern:** Verhalten aus einem schnellen und einem langsamen Zufallsprozess gibt eine Mischung zweier Exponentialverteilungen. Plotten: **log Häufigkeit**, nicht log Überleben (Punkte unabhängig); nichtlinearer Fit, Varianzanalyse testet zwei gegen einen Prozess. Kriterium zur Trennung von Slater & Lester. **Bei uns:** das Zwei-Prozess-Modell; wir fitten per Maximum Likelihood mit Zensierung statt per Kurvenfit.

</details>
<details class="deep"><summary>Slater & Lester (1982) – Minimising errors in splitting behaviour into bouts, *Behaviour*</summary>

**Kern:** Die Grenze t_c = ln(N_f λ_f / (N_s λ_s)) / (λ_f − λ_s) minimiert die Zahl falsch zugeordneter Ereignisse. Aus dem Abstract: Ist die Fehlzuordnung groß, ist die Bout-Analyse womöglich nicht sinnvoll. **Bei uns:** τ = 4,37 s (gerundet 4,5 s); erwartete Fehlzuordnung 1,6 % + 4,5 % → klein genug. Nur Abstract gelesen; Formel im Code nachgerechnet.

</details>
<details class="deep"><summary>Langton, Collett & Sibly (1995); McLachlan (1987); Efron (1979, 1981)</summary>

**Langton et al.:** Mischung per **Maximum Likelihood** auf den Intervallen selbst statt per Kurvenfit; Likelihood-Ratio-Test, ob Bouts existieren. **McLachlan:** Der LR für die Zahl der Mischkomponenten folgt keiner Chi-Quadrat-Verteilung → per parametrischem Bootstrap schätzen. **Efron 1979:** der Bootstrap. **Efron 1981:** Bootstrap mit zensierten Daten (Zensierungszeiten aus dem umgekehrten Kaplan–Meier). **Bei uns:** p = 0,005 für „zwei Prozesse“ mit 199 Simulationen.

</details>
<details class="deep"><summary>Royston & Parmar (2013); Peterson (1976); Little (1961)</summary>

**Royston & Parmar:** Restricted Mean Survival Time = Fläche unter S(t) bis L, interpretierbar als „mittlere Dauer, wenn alles bei L abgeschnitten wird“. **Peterson:** Bei abhängiger Zensierung ist S(t) nur in scharfen Grenzen bestimmt (unsere Grenzen 0,16–0,97). **Little:** L = λW, mittlere Zahl im System = Ankunftsrate × mittlere Verweildauer – liefert nur ein Mittel, keinen Anteil über τ.

</details>
<details class="deep"><summary>van der Laan & McKeague (1998); Goetghebeur & Ryan (1995); Reisser et al. (2020) (aus der Recherche, nicht umgesetzt)</summary>

**van der Laan & McKeague / Goetghebeur & Ryan:** Wenn der *Typ* eines Endes unsicher ist (bei uns: „ins Loch“ oder „verloren“? – genau die Flugloch-Frage aus [00 §2](00_flugloch.md)), ist der naive Schätzer inkonsistent; man gewichtet jedes unsichere Ende mit der Wahrscheinlichkeit, dass es ein echtes Ende ist. **Reisser et al. (Einzelmolekül-Verweilzeiten):** Bleichen des Farbstoffs ist von echtem Ablösen nicht zu unterscheiden und multipliziert die wahre Überlebenskurve – trennbar, indem man eine Bedingung variiert, die nur die Verlustrate ändert. Für Bienen wäre das die Dichte. Und: 80 % der *Ereignisse*, aber nur 6 % der gebundenen *Moleküle* gehörten zur schnellen Klasse – dasselbe Muster wie bei uns: wenige lange Aufenthalte tragen fast alle Bienen-Sekunden.

</details>

### 6.6 Gegen verlorene Spuren: was die Recherche gefunden hat (Discussion)
<details class="deep"><summary>Gal, Saragosti & Kronauer (2020) – anTraX, *eLife*</summary>

**Kern:** dichte Ameisenkolonien mit Farbmarken; Spuren an jedem Verschmelzen/Teilen schneiden, Identitäten nur nach eindeutigen Regeln durch den Graphen weitergeben, bei Widerspruch abbrechen. **Zahlen:** Anteil der Ameisen-Bilder mit Identität 0,24–0,28 → **0,79–0,93** bei sinkendem Fehler; im einen Datensatz mit offenem Rand nur 0,07 → 0,48. Voraussetzung: jede Identität muss mindestens einmal erkannt werden (Farbmarke). **Bei uns (B5):** ohne Marken nur 16 eindeutige Fälle in 33 s → kein Gewinn.

</details>
<details class="deep"><summary>Schiegg et al. (2013) – Conservation Tracking, *ICCV*; Jaqaman et al. (2008) u-track, *Nat. Methods*</summary>

**Conservation Tracking:** jede Detektion trägt eine Objektzahl; hinein = heraus; Entstehen/Verschwinden kosten. Auf dichten Drosophila-Daten verschmolzene Objekte zurück zu Identitäten mit f 0,68; Verschmelzungen erkannt mit f 0,76 gegenüber 0,49 für einen lokalen Klassifikator; robust über 720 Einstellungen. In ilastik umgesetzt. **u-track:** Lücken schließen, Verschmelzen und Teilen in **einer** globalen Zuordnung (LapTrack als Python-Version). **Für uns:** die richtige Denkweise („die versteckte Biene ist *in* der Nachbarin“), aber 2-hinein/2-heraus bleibt ohne Aussehen unentscheidbar.

</details>
<details class="deep"><summary>Zhang, Li & Nevatia (2008) – Explicit Occlusion Model, *CVPR*</summary>

**Kern:** Hypothesen für verdeckte Objekte an der Position des Verdeckers einsetzen. **Zahlen (CAVIAR):** mostly tracked 104 → 120, Fragmente 58 → 20, aber **ID-Wechsel 7 → 15**. **Lehre:** Auffüllen hält Aufenthalte zusammen, entscheidet aber nicht, *wer* wieder herauskommt.

</details>
<details class="deep"><summary>Pérez-Escudero et al. (2014) idTracker, *Nat. Methods*; Romero-Ferrero et al. (2019) idtracker.ai; Lauer et al. (2022) DeepLabCut multi-animal, *Nat. Methods*</summary>

**idTracker:** pro Tier ein „Fingerabdruck“ aus Bildmerkmalen; Kreuzungen werden erkannt, Identität danach neu zugewiesen. **idtracker.ai:** zwei Netze (Kreuzung ja/nein; Identität), > 99 % richtige Identitäten bei bis zu ~100 Tieren im Labor; die neue kontrastive Version lernt Identität ohne Labels, setzt aber eine **feste, bekannte Tierzahl** voraus (geschlossene Arena). **DeepLabCut multi-animal:** Spurstücke global zusammenfügen. **Bei uns (A1):** Kontakt-Schnitte + globales Verknüpfen, kein Gewinn; ein offenes Flugbrett hat keine feste Tierzahl.

</details>
<details class="deep"><summary>Du et al. (2023) – StrongSORT mit AFLink und GSI, *IEEE Trans. Multimedia*</summary>

**Kern:** AFLink = kleines Modell, das zwei Spurstücke nur anhand von Ort und Zeit („appearance-free“) global verknüpft; GSI = Lücken mit Gauß-Prozess-Interpolation glätten. **Bei uns (A2):** längere Lücken mit Identitätsvektor verknüpft – verbindet verschiedene Bienen (F1 0,43–0,57).

</details>
<details class="deep"><summary>BiVOSIA (Preprint, Europe PMC PPR1091310) – Video-Segmentierung von Wühlmaus-Paaren</summary>

**Kern:** ein Video-Segmentierungsmodell (Cutie) vorwärts und rückwärts; wo beide sich widersprechen, wird das Bild zur Prüfung markiert. Vertauschungen um zwei Größenordnungen reduziert, < 0,3 % der Bilder markiert. Die Autoren nennen als Grenze die **vollständige Verdeckung mehrerer Individuen**. **Bei uns (B2):** Widersprüche zensiert statt geraten → Anteil besser (−0,009), F1 schlechter.

</details>
<details class="deep"><summary>Goldenshluger (arXiv 1508.00076) – Verteilung aus der Zahl im M/G/∞-System; Kim et al. (2015) MHT</summary>

**Goldenshluger:** In einem System mit zufälligen Ankünften und unendlich vielen „Plätzen“ bestimmt die Zeitreihe der Anzahl allein die Verweildauerverteilung (bis auf ihr Mittel). **Bei uns (B3):** gescheitert, weil die Zahl *sichtbare* Bienen zählt. **MHT** (Multiple Hypothesis Tracking, Kim et al. 2015): mehrere Zuordnungshypothesen über ein Zeitfenster offen halten; der Gewinn kam dort vom Aussehen, und 2–3 s Verdeckung bei 60 Bildern/s wären 120–180 Bilder Fenster → nicht empfohlen.

</details>

### 6.7 Vorlesung und Arbeitsweise
<details class="deep"><summary>Picard (2021) – torch.manual_seed(3407) is all you need, arXiv 2109.08203</summary>

**Kern:** Bei vielen Trainingsläufen nur mit anderem Seed schwanken Ergebnisse deutlich (auf CIFAR-10 laut Vorlesung um 1,82 Punkte). Ein Gewinn kleiner als die Seed-Streuung ist keiner. **Bei uns:** jede Konfiguration mit Seed 0 und 1, Streuung 0,004–0,007 AP50; keine Behauptung unterhalb.

</details>
<details class="deep"><summary>Settles (2009) – Active Learning Literature Survey</summary>

**Kern:** Überblick über Strategien, das Modell die nützlichsten Labels anfragen zu lassen (Unsicherheit, Komitee, erwartete Änderung) und ihre Fallen (verzerrte Stichprobe). **Bei uns:** Ja/Nein-Fragen zu Verknüpfungen mit ~15 % Zufallsfragen als Kontrolle.

</details>
<details class="deep"><summary>Huyen (2022) – Designing Machine Learning Systems (Kursgrundlage)</summary>

**Kern:** ML-System = Daten, Modell, Einsatz, Überwachung, Geschäftsziel; Reihenfolge Feature → Metrik → Daten → Methode; Daten schlagen Algorithmen. **Bei uns:** die drei Evaluationsebenen (System statt nur Modell), Baseline zuerst, Labelrichtlinie versioniert, einmaliger Test.

</details>

## Was noch fehlt (ehrlich, steht auch in open-questions)
- Slater & Lester (1982) nur als Abstract gelesen (Formel im Code nachgerechnet); Butler & Free (1952) nicht beschaffbar.
- Die Quellen in §4–5 und die Recherche-Quellen in §6.2 (BCNet, CrowdDet, MEGA, Copy-Paste), §6.4 (Meyers) und §6.6 sind bibliografisch geprüft bzw. von der Recherche aus der Primärquelle zitiert (Titel, Venue, Jahr, Kernaussage aus dem Abstract), **nicht im Volltext gelesen**. Zitiere sie nur mit der Aussage, die hier steht.

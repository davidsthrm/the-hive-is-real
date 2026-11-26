# 05 – Literaturkarte: übernommen, inspiriert, Alternativen, andere Bereiche

Primärquellen. ✔ = bibliografische Angaben geprüft (Crossref, Verlags- oder Konferenzseite, arXiv). Was wir aus jeder Quelle **genommen** haben, steht daneben. Die sieben Kernquellen zum Bienenverhalten wurden im Volltext gelesen ([research_lingering.md §7](../research/research_lingering.md)).

## 1. Biologie und Motivation (Intro, Folie 1)
| Quelle | was wir übernommen haben |
|---|---|
| Sledevič, Serackis, Matuzevičius, Plonis & Vdoviak (2025). Visual recognition of honeybee behavior patterns at the hive entrance. *PLOS ONE* 20(2):e0318401 ✔ | nächstliegende Arbeit (YOLOv8 + Tracking am Flugbrett); Flugbrett als Fenster ins Volk; Durchgänger < 1 s; Zone als Polygon; Fächeln, Waschbrett, Abwehr |
| Rodriguez et al. (2022). Automated video monitoring of unmarked and marked honey bees at the hive entrance. *Front Comput Sci* 3:769338 ✔ | die **Lücke** (zählen Ein-/Ausflüge, nicht Dauer); Fragmentierung und ID-Wechsel am Flugloch; MT als Metrik; ausfliegende Bienen bleiben länger und reißen öfter |
| Moore, Breed & Moor (1987). The guard honey bee. *Anim Behav* 35:1159–1167 ✔ | Wächter-Bouts meist < 1 min (Mittel 13–40 s) → τ-Größenordnung |
| Nouvian, Reinhard & Giurfa (2016). The defensive response of the honeybee. *J Exp Biol* 219:3505–3517 ✔ | Wächterzahl ↔ Verteidigung; Inspektionen 1–5 s, manchmal ≥ 30 s |
| Couvillon et al. (2008). En garde. *Anim Behav* 76:1653–1658 ✔ | Wächter ändern sich binnen 15 min → 5-min-Fenster |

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
| Bozek et al. (2018), Pixel personality for dense object tracking in a 2D honeybee hive, arXiv 1812.11797 ✔ | Identität aus Aussehen im dichten Stock; MT 46 % über 5 min, 71–74 % über 2 min | unser Ziel 75 % MT in dieser Größenordnung; erreicht 44 % |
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
| Ohne Tracking: Littles Gesetz L = λW | Little (1961), *Oper Res* 9:383–387 ✔ | mittlere Dauer = mittlere Zahl auf dem Brett / Ankunftsrate | nur ein Mittelwert, kein Anteil über τ; die Ankunftsrate braucht wieder Tracking ([qa_prep §4](../presentation/qa_prep.md)) |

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

## Was noch fehlt (ehrlich, steht auch in open-questions)
- Slater & Lester (1982) nur als Abstract gelesen (Formel im Code nachgerechnet); Butler & Free (1952) nicht beschaffbar.
- Die neuen Quellen in §4–5 sind bibliografisch geprüft (Titel, Venue, Jahr, Kernaussage aus dem Abstract), **nicht im Volltext gelesen**. Zitiere sie nur mit der Aussage, die hier steht.

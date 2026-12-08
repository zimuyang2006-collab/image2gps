# Image2GPS 视频稿

总长约 1300 词，按每分钟 140 词算约 9.3 分钟，加上演示等待时间，控制在 10 分钟以内。
第 20 页（附录）和第 21 页（参考文献）不讲。讲稿也已写进 PPT 每页的备注，录屏时可以开演示者视图看着读。

## 读音

| 词 | 读法 | 是什么 |
|---|---|---|
| SALAD | 跟 salad（沙拉）一样，/ˈsæləd/ | 预训练的地点识别模型，看整体布局 |
| VLAD | 像人名 Vlad，/vlæd/（也可以逐个字母读 V-L-A-D） | 把图切成小块、按 64 个"视觉词"计数，看局部细节 |
| LoFTR | "loft-er"，/ˈlɔːftər/ | 找两张照片之间的对应点 |
| RANSAC | "ran-sack"，/ˈrænsæk/ | 从对应点里挑出符合同一相机几何的（内点） |
| DINOv2 | "dino v-two"，dino 读 /ˈdaɪnoʊ/（恐龙那个 dino） | Meta 的预训练视觉模型，SALAD 和 VLAD 都建立在它上面 |
| ConvNeXt | "conv-next" | 我微调过的 CNN，输出 7×7 特征图 |
| inliers | "in-liers" | 内点 |
| haversine | /ˈhævərsaɪn/ | 球面距离公式 |
| z-score | "zee-score" | 标准化分数 |

## 演示怎么录

第 18 页时切到终端，在项目根目录运行：

```powershell
.venv5190\Scripts\python.exe v1\demo_predict.py
```

大约 1 分钟（加载 5 s，每张 8–20 s）。录的时候可以把等待剪掉。输出应是 7.8 m、6.3 m、3.4 m。
想同时弹出三张照片，在命令后面加 `--show`。

## 逐页讲稿

### Slide 1: Title slide  (~23 s)

Hi, I'm Zimu Yang, and this is my CIS 5190 final project, Image2GPS. The idea is simple: you give the model one photo taken around the engineering part of campus, and it tells you where that photo was taken. My final model is about eleven metres off on the hidden test set. The course baseline was sixty-three.

### Slide 2: The task and my result  (~14 s)

The input is one photo, resized to 224 by 224, and the output is latitude and longitude. The score is the average distance to the true spot, and everything has to run on a CPU.

### Slide 3: Data collection: eight photos per station  (~14 s)

All the data is mine. One phone, same routine every time: stand on the walkway, turn in place, and take eight portrait photos about 45 degrees apart. I shot five sessions, 1,556 photos in total.

### Slide 4: Coverage of the test region  (~13 s)

This map is how I planned my re-shoots. Blue is the first week, and you can see whole walkways with nothing on them, so the orange and green sessions went exactly there.

### Slide 5: Cleaning noisy GPS labels  (~32 s)

Phone GPS is noisy, and on December first it drifted up to nineteen metres next to buildings. Two fixes. Photos within two and a half metres form a station and all get its median position. For the drift, I used geometry: if a new photo clearly shows the same scene as an older one, its label should be close to the older label. Where it wasn't, I removed the photo, 28 in total. Correcting them instead made the leaderboard worse.

### Slide 6: Final model: retrieve, verify, average  (~31 s)

Here's the final model. Why retrieval? I first tried predicting coordinates directly, then classifying into regions, and both got stuck, at 63 and 36 metres. Retrieval works better because every photo of mine already has a GPS label. If I can find my photo that shows the same view, I basically know where I am. So, step one finds the most similar photos, step two checks them with geometry, and step three averages the ones that pass.

### Slide 7: Where the 3×3 cells and the 7×7 locations come from  (~38 s)

First, where the three-by-three and seven-by-seven grids come from. The photo goes through ConvNeXt, a CNN I fine-tuned on my photos. Its last layer is a seven-by-seven grid: 49 small patches, each described by a vector. I use this grid in two separate ways. For retrieval, I average it into three-by-three cells and leave out the cells that look like nothing in my photos. For verification, I just count how many of the 49 patches look new. If it's twelve or more, something big and unfamiliar is in the picture, so I check more candidates later.

### Slide 8: Step 1a: ignore what my photos have never seen  (~48 s)

Here it is on two photos. On the left, a normal one: three cells are left out, but only five patches look new, so nothing special happens. On the right, there's a construction trailer that never appears in my photos. Seven cells are left out, sixteen patches look new, and the gate turns on. The problem I wanted to solve: new objects pull the search toward the wrong place. Did it work? Honestly, not much. The cell filter improved my holdout by a third of a metre, which is within noise. And almost none of my test photos trigger the gate, so I couldn't measure it in the final model. They don't hurt, but I can't claim they help.

### Slide 9: Step 1b: three descriptors, one ranking  (~49 s)

Step one-b: three different ways to describe a photo. Why three? Because each one fails in a different way. ConvNeXt knows this campus, but here it finds a similar path 23 metres away. SALAD, like the food, is a pretrained place-recognition model built on DINOv2. It looks at the overall layout and gets the building right. VLAD, said like the name Vlad, cuts the image into small patches, assigns each one to one of 64 visual words learned from my photos, and counts them, so it's good at local details. Alone, each branch picks a wrong place. Together, the top photo is 7.8 metres away. On my holdout, adding DINOv2 features was the biggest single gain, from about 18 to 13.6 metres.

### Slide 10: Step 1c: fusing the three scores  (~30 s)

How do I combine them? I can't just add the raw scores, because they live on different scales. SALAD's scores are packed tight; ConvNeXt's spread out twice as wide. Added raw, the widest one would win. So for each branch I compute a z-score: how far above average this photo is, compared with all 1,528 of my photos. Then I add the three. Here, the winner wins mostly because SALAD is very sure about it.

### Slide 11: Steps 2 and 3: verify, then average  (~52 s)

Step two is verification, and that's where a lot of the accuracy comes from. Retrieval only says these look alike, and campus is full of look-alike paths and trees. So I take the top seven candidates and run LoFTR, which finds matching points between two photos. Many of those matches are wrong, especially on leaves. RANSAC keeps only the matches that fit one camera geometry. Those are the inliers. Same place: dozens or hundreds. Just similar: usually single digits. A candidate passes with at least 20 inliers and at least half of the best one. Step three averages the passing photos, weighted by inliers. Here that's 6.3 metres, versus 8.9 from retrieval alone. On the holdout, averaging instead of taking only the best photo cut the error from 15.4 to 13.7.

### Slide 12: Why verification matters: one example  (~23 s)

Here's the trailer photo again. LoFTR finds 15 consistent matches with the right photo, and only 7 with a place 53 metres away, so that one is rejected. Final error: 3.4 metres. To be fair, in the final model this photo was already ranked first, so it would have ended up at 3.4 metres even without the gate.

### Slide 13: Evaluation protocol: hold out whole stations  (~22 s)

How did I test this without fooling myself? I held out fourteen whole stations, removed them from the database and retrained without them, so I test on places the model has never seen. I changed one thing at a time and kept it only if it helped by more than about 0.3 metres, roughly the noise.

### Slide 14: Ablation: one component at a time  (~9 s)

Step by step, the holdout error goes from 19.4 metres for ConvNeXt alone to 10.7 for the final model, 45 percent lower.

### Slide 15: Leaderboard: 63.41 m → 11.35 m  (~11 s)

These are all my leaderboard submissions. The big early drops came from changing the method. But around twelve metres, each method change gave less than half a metre.

### Slide 16: Exploration: is the bottleneck data or method?  (~31 s)

So my exploration question was: is the bottleneck the data or the method? Late in the project, 197 photos at walkways I hadn't covered cut 1.2 metres. That's three times my last method change. But data saturates too: once the walkways were covered, 279 more photos gave almost nothing. And even an oracle that always picks the nearest photo is 6.5 metres off on new places. So most of the remaining error is about coverage, not the algorithm.

### Slide 17: Robustness to distribution shift  (~12 s)

In a stress test, brightness and compression barely matter, blur and crops cost one to two metres, and sideways or mirrored photos break it, because all my photos are upright portraits.

### Slide 18: Demo: predictions on the course sample photos  (~24 s)

Now a quick live demo. This runs the exact files I uploaded to the leaderboard, on a CPU. [Switch to the terminal and run the demo command.] It loads the model and predicts three sample photos: 7.8 metres, 6.3, and the trailer photo, 3.4. Over all ten sample photos the mean is 6.7, but eight of them were taken at one spot, so it's a sanity check, not a score.

### Slide 19: Takeaways and limitations  (~43 s)

To wrap up. Retrieval plus geometric verification is what made this work, from 63 down to 11.35 metres. Later on, more photos in the right places helped more than more model. And to be honest about the weak spots: the cell filter and the gate weren't shown to help in the final model. If I kept going, I'd collect more varied photos, at other times of day and with other phones, rather than build a bigger model. This was a solo project: I took all the photos and made the design decisions, and I wrote the code with Claude Code, an AI coding assistant. Thanks for watching.

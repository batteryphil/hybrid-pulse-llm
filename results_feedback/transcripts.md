# 100-Iteration Feedback Loop Transcripts & Latent Thoughts

## Discrete Self-Feeding Text Loops (`20 tokens -> next prompt × 100`)

### Track: `science_greedy`

#### `baseline_frozen` (first_repeat=15, period=4, tail20_div=0.040)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\n\nThe reason ice floats is because the molecules in the liquid water are arranged in a way`
- **Iter 2:** ` that allows them to move freely. The molecules in the air are arranged in a way that makes it`
- **Iter 3:** ` possible for them to move freely.\n\nThe molecules in the air are arranged in a way that`
- **Iter 5:** ` them to move freely.\n\nThe molecules in the air are arranged in a way that allows them`
- **Iter 10:** ` a way that allows them to move freely. The molecules are arranged in a way that allows them to`
- **Iter 20:** `\nThe molecules are arranged in a way that allows them to move freely.\n\nThe molecules are`
- **Iter 35:** ` move freely.\n\nThe molecules are arranged in a way that allows them to move freely.\n`
- **Iter 50:** ` that allows them to move freely.\n\nThe molecules are arranged in a way that allows them to`
- **Iter 75:** ` move freely.\n\nThe molecules are arranged in a way that allows them to move freely.\n`
- **Iter 100:** `\nThe molecules are arranged in a way that allows them to move freely.\n\nThe molecules are`

#### `scattered_dense_mlp_500k` (first_repeat=14, period=4, tail20_div=0.137)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: What is the name of the solid that forms when ice melts?\nAnswer:`
- **Iter 2:** ` ice<|endoftext|>Goal: How to make a homemade ice cream sundae?\nSolution: Pour 1`
- **Iter 3:** `/2 cup of vanilla ice cream into a 1/2 cup of ice cream.<|endoftext|>Goal`
- **Iter 5:** ` of ice cream into a 1/2 cup of ice cream mold.<|endoftext|>Goal: How to`
- **Iter 10:** ` sundae?\nSolution: Pour 1/2 cup of ice cream into a 1/`
- **Iter 20:** ` homemade ice cream sundae.\nSolution: Pour 1/2 cup of ice cream into a`
- **Iter 35:** `2 cup of ice cream mold and place on a cookie sheet.<|endoftext|>Goal: How to make a`
- **Iter 50:** ` sundae?\nSolution: Pour 1/2 cup of ice cream into a 1/`
- **Iter 75:** `2 cup of ice cream mold and place on a cookie sheet.<|endoftext|>Goal: How to make a`
- **Iter 100:** ` homemade ice cream sundae.\nSolution: Pour 1/2 cup of ice cream into a`

#### `scattered_pulse_stateless` (first_repeat=18, period=1, tail20_div=0.034)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: What is the name of the solid that floats on liquid water?\nAnswer:`
- **Iter 2:** ` water<|endoftext|>Question: A person who is a member of the same family as a person who is a`
- **Iter 3:** ` member of the same species is called\nAnswer: a monophyletic group<|endoftext|>Question: A person`
- **Iter 5:** `<|endoftext|>Goal: How to make a homemade ice cream sundae.\nSolution: Make a cup of`
- **Iter 10:** ` How to make a homemade ice cream?\nSolution: To make ice cream, you can use a`
- **Iter 20:** `. The carbon atom is bonded to four oxygen atoms. The carbon atom is bonded to four oxygen atoms`
- **Iter 35:** `. The carbon atom is bonded to four oxygen atoms. The carbon atom is bonded to four oxygen atoms`
- **Iter 50:** `. The carbon atom is bonded to four oxygen atoms. The carbon atom is bonded to four oxygen atoms`
- **Iter 75:** `. The carbon atom is bonded to four oxygen atoms. The carbon atom is bonded to four oxygen atoms`
- **Iter 100:** `. The carbon atom is bonded to four oxygen atoms. The carbon atom is bonded to four oxygen atoms`

#### `scattered_pulse_stateful` (first_repeat=36, period=22, tail20_div=0.177)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: What is the name of the solid that floats on liquid water?\nAnswer:`
- **Iter 2:** ` water<|endoftext|>Question: Which of the following is a type of energy?\nAnswer: heat<|endoftext|>Question`
- **Iter 3:** `: Which of the following is a type of energy?\nAnswer: kinetic energy<|endoftext|>Question: Which`
- **Iter 5:** ` following is a type of energy?\nAnswer: kinetic energy<|endoftext|>Question: Which of the following is`
- **Iter 10:** `<|endoftext|>Question: Which of the following is a type of energy?\nAnswer: kinetic<|endoftext|>Question:`
- **Iter 20:** `\nAnswer: potential<|endoftext|>Question: Which of the following is a type of energy?\nAnswer:`
- **Iter 35:** ` of energy?\nAnswer: potential energy<|endoftext|>Question: Which of the following is a type of energy`
- **Iter 50:** `\nAnswer: potential energy<|endoftext|>Question: Which of the following is a type of energy?\nAnswer`
- **Iter 75:** `Question: Which of the following is a type of energy?\nAnswer: potential<|endoftext|>Question: Which`
- **Iter 100:** ` the following is a type of energy?\nAnswer: potential energy<|endoftext|>Question: Which of the following`

#### `scattered_mesh_stateless` (first_repeat=99, period=43, tail20_div=0.214)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: What is the name of the substance that floats on liquid water?\nAnswer:`
- **Iter 2:** ` water<|endoftext|>Question: A person who is a member of the same family as a person who is a`
- **Iter 3:** ` member of the same family is most likely to be\nAnswer: a member of the same family<|endoftext|>`
- **Iter 5:** ` kinetic energy<|endoftext|>Question: Which of the following is a type of energy that is used up?\n`
- **Iter 10:** ` chemical energy<|endoftext|>Goal: How to make a homemade ice cream sundae.\nSolution: Pour `
- **Iter 20:** ` flour, 1 cup of cornstarch, 1 cup of cornmeal, 1 cup of`
- **Iter 35:** `, 1 cup of flour, 1 cup of salt, 1 cup of sugar, `
- **Iter 50:** `/2 cup of milk, 1/2 cup of salt, 1/2 cup of`
- **Iter 75:** ` of flour, 1/2 cup of cornstarch, 1/2 cup of cornstarch`
- **Iter 100:** ` 1/2 cup of cornstarch, 1/2 cup of flour, 1/`

#### `scattered_mesh_stateful` (first_repeat=12, period=9, tail20_div=0.086)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: What is the name of the substance that floats on liquid water?\nAnswer:`
- **Iter 2:** ` water<|endoftext|>Question: Which of the following is a type of energy?\nAnswer: kinetic energy<|endoftext|>`
- **Iter 3:** `Question: Which of the following is a type of energy?\nAnswer: potential energy<|endoftext|>Question:`
- **Iter 5:** ` the following is a type of energy?\nAnswer: potential energy<|endoftext|>Question: Which of the following`
- **Iter 10:** `: kinetic energy<|endoftext|>Question: Which of the following is a type of energy?\nAnswer: potential`
- **Iter 20:** ` energy<|endoftext|>Question: Which of the following is a type of energy?\nAnswer: kinetic energy<|endoftext|>`
- **Iter 35:** ` energy?\nAnswer: kinetic energy<|endoftext|>Question: Which of the following is a type of energy?`
- **Iter 50:** ` the following is a type of energy?\nAnswer: potential energy<|endoftext|>Question: Which of the following`
- **Iter 75:** `Question: Which of the following is a type of energy?\nAnswer: potential energy<|endoftext|>Question:`
- **Iter 100:** `: kinetic energy<|endoftext|>Question: Which of the following is a type of energy?\nAnswer: potential`

### Track: `science_sampled`

#### `baseline_frozen` (first_repeat=None, period=None, tail20_div=0.871)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\n\nThe ice-free layer is so thin that the solid water molecules are so far apart`
- **Iter 2:** ` that the molecules don't interact much with each other.\n\nIf the ice were solid, it`
- **Iter 3:** ` would not act as a liquid. Ice is solid because it is made up of molecules that are very`
- **Iter 5:** ` harder for them to fit in the same space. This creates a force that tries to push them apart`
- **Iter 10:** ` mass of the object by the density of the substance.\n\nThe mass of the Earth is about`
- **Iter 20:** ` the mass of the copper?\n\n1. 👍 0\n2. 👎`
- **Iter 35:** ` to define. It is the\npsychic element, the element of passion, which is responsible for`
- **Iter 50:** `The French commander, in view of the circumstances, gave orders to the\ncommander of the infantry`
- **Iter 75:** ` been a while since I've talked to you. You've been in the news a lot, and`
- **Iter 100:** `"I suppose there is," said Mr. Turner.\n\n"What, then, is it`

#### `scattered_dense_mlp_500k` (first_repeat=None, period=None, tail20_div=0.954)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: Ice floats on liquid water because it is denser than liquid water?\nAnswer:`
- **Iter 2:** ` liquid<|endoftext|>Question: The adult male of a bird species may be in a\nAnswer: active or`
- **Iter 3:** ` passive<|endoftext|>Question: A scientist believes that the main cause of the depletion of the ozone layer is\n`
- **Iter 5:** ` the carpet and rinse it.<|endoftext|>Goal: How to dry a towel?\nSolution: Pour a`
- **Iter 10:** ` a car from starting.\nSolution: Remove the key from the ignition.<|endoftext|>Context: Eukary`
- **Iter 20:** ` to be found in the ocean?\nAnswer: fish<|endoftext|>Goal: how to make the Best Chocolate`
- **Iter 35:** ` blood cells, and red blood cells. Plasma is made up of about 90% water and`
- **Iter 50:** ` to cell-surface antigens?\nAnswer: T-cell receptor<|endoftext|>Goal: how to make a`
- **Iter 75:** `<|endoftext|>Question: The rate at which a gas is changing its state is related to the amount of\n`
- **Iter 100:** `0 , 171 , 172 , 173 , 17`

#### `scattered_pulse_stateless` (first_repeat=None, period=None, tail20_div=0.948)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: Ice floats on liquid water because it has a crystal lattice that is less dense than`
- **Iter 2:** ` water?\nAnswer: liquid<|endoftext|>Goal: To fix a broken glass bottle.\nSolution: Fill`
- **Iter 3:** ` the bottle with water and place it in the refrigerator.<|endoftext|>Goal: How to make a homemade apple`
- **Iter 5:** `-purpose flour, 1/4 cup sugar, 1/4 cup baking powder, `
- **Iter 10:** ` 1/2 teaspoon toasted almonds, 1/2 teaspoon dried sage, 1/`
- **Iter 20:** ` receive sensory information from the body and to interpret it.\nQuestion: The first purpose of the brain`
- **Iter 35:** ` for a party?\nSolution: Add sugar, butter, and cream cheese to a bowl. Add`
- **Iter 50:** ` a spoon until the pieces are dissolved.  Sprinkle with powdered sugar and sprinkle with salt.<|endoftext|>`
- **Iter 75:** ` of a protein. Each protein has a unique amino acid sequence, which is defined by the order of`
- **Iter 100:** ` comets.\nQuestion: What is the name of the sun's closest star?\nAnswer: sun`

#### `scattered_pulse_stateful` (first_repeat=31, period=3, tail20_div=0.878)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: Ice floats on liquid water because it has a crystal lattice that is less dense than`
- **Iter 2:** ` water?\nAnswer: liquid<|endoftext|>Goal: To fix a broken screw\nSolution: Using a file`
- **Iter 3:** `, sand the screw until it is smooth<|endoftext|>Goal: How to make a homemade food thermometer.\n`
- **Iter 5:** ` leaves of a plant without using a dryer\nSolution: Hang the plant in a room with no drafts`
- **Iter 10:** `<|endoftext|>Goal: To make a comb\nSolution: Take a 1000 gram cube of`
- **Iter 20:** ` . The band has been described as a " classic " and " a classic " by Rolling Stone .`
- **Iter 35:** ` ”\n<|endoftext|> @.-= The company began working with the U.S. Army in 1`
- **Iter 50:** ` Lichfield and West Oxfordshire county council , and the 20th century was marked by`
- **Iter 75:** ` The city of Montreal is a regional centre in the province of Quebec . Its municipal council is made up`
- **Iter 100:** `91 – 1502 ) were brothers and sisters who served as ministers in the Benedict`

#### `scattered_mesh_stateless` (first_repeat=None, period=None, tail20_div=0.907)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: Ice floats on liquid water because it has a a lower density than what?\n`
- **Iter 2:** `Answer: liquid water<|endoftext|>Question: Which of these is not a component of the solar system?\n`
- **Iter 3:** `Answer: Venus<|endoftext|>Question: How does a natural disaster affect the economy?\nAnswer: It creates`
- **Iter 5:** ` is “strains.” A strain is a group of different bacteria that are genetically identical. Strains`
- **Iter 10:** ` of a natural gas?\nAnswer: The sun<|endoftext|>Question: Which of the following is true of`
- **Iter 20:** ` is a mixture of minerals, water, and organic matter. Bacteria are very small, single-celled`
- **Iter 35:** `\n\n<|endoftext|>Context: Most living things on Earth are multicellular. A multicellular organism is one in`
- **Iter 50:** ` that separates the cytoplasm from the extracellular space. The plasma membrane is the boundary of the cell and is`
- **Iter 75:** ` metal edge of the knife and put the broken part back into the knife<|endoftext|>Goal: To keep a`
- **Iter 100:** ` of energy?\nAnswer: a human body<|endoftext|>Context: There are two ways that the DNA in`

#### `scattered_mesh_stateful` (first_repeat=None, period=None, tail20_div=0.965)

- **Iter 0:** `Why does ice float on liquid water? Because frozen water molecules arrange into a crystal lattice that is less dense than liquid water`
- **Iter 1:** `.\nQuestion: Ice floats on liquid water because it has a a lower density than what?\n`
- **Iter 2:** `Answer: liquid water<|endoftext|>Question: Which of these is not a component of the cell wall?\n`
- **Iter 3:** `Answer: the cell membrane<|endoftext|>Question: A pair of cilia are found on the surface of what`
- **Iter 5:** ` Put some of your chilli in a saucepan and cook over a medium heat for about 2`
- **Iter 10:** ` and add a little more. 3. Cover the jar with a piece of foil and shake.`
- **Iter 20:** ` The phosphatidylserine is not present in the plasma membrane. The phosphatidyl`
- **Iter 35:** `Solution: Pour a small amount of dish detergent on the surface of the dish.<|endoftext|>Context: At`
- **Iter 50:** `<|endoftext|>Question: Which of these is the result of a natural chemical change?\nAnswer: a chemical`
- **Iter 75:** `.<|endoftext|>Question: An organism must be able to live in what environment in order to survive?\n`
- **Iter 100:** ` inner ear is the organ of hearing, which is composed of three semicircular canals, two of`

### Track: `creative_greedy`

#### `baseline_frozen` (first_repeat=5, period=2, tail20_div=0.020)

- **Iter 0:** `At the edge of the quiet silver forest, a strange blue pulse of light began to rhythmically echo across the dark valley`
- **Iter 1:** `.\n\n"It's a sign of the gods," said the voice of the man who had`
- **Iter 2:** `\nbeen the first to speak. "It's a sign of the gods. It's a sign`
- **Iter 3:** ` of the gods. It's a sign of the gods. It's a sign of the gods.`
- **Iter 5:** ` of the gods. It's a sign of the gods. It's a sign of the gods.`
- **Iter 10:** ` It's a sign of the gods. It's a sign of the gods. It's a sign`
- **Iter 20:** ` It's a sign of the gods. It's a sign of the gods. It's a sign`
- **Iter 35:** ` of the gods. It's a sign of the gods. It's a sign of the gods.`
- **Iter 50:** ` It's a sign of the gods. It's a sign of the gods. It's a sign`
- **Iter 75:** ` of the gods. It's a sign of the gods. It's a sign of the gods.`
- **Iter 100:** ` It's a sign of the gods. It's a sign of the gods. It's a sign`

#### `scattered_dense_mlp_500k` (first_repeat=21, period=4, tail20_div=0.137)

- **Iter 0:** `At the edge of the quiet silver forest, a strange blue pulse of light began to rhythmically echo across the dark valley`
- **Iter 1:** `. The sound was so loud that it was almost impossible to hear the sound of the forest itself.`
- **Iter 2:** `\nQuestion: What is the sound of the forest that is so loud that it is almost impossible to`
- **Iter 3:** ` hear?\nAnswer: thunder<|endoftext|>Goal: How to make a homemade ice cream sundae?\n`
- **Iter 5:** ` to make a homemade ice cream sundae?\nSolution: Pour 1/2 cup of powdered`
- **Iter 10:** `1/2 cup of ice cream into a 1/2 cup of ice cream mold.<|endoftext|>`
- **Iter 20:** ` 1/2 cup of ice cream mold.<|endoftext|>Goal: How to make a homemade ice cream`
- **Iter 35:** ` homemade ice cream sundae.\nSolution: Pour 1/2 cup of ice cream into a`
- **Iter 50:** `2 cup of ice cream mold and place on a cookie sheet.<|endoftext|>Goal: How to make a`
- **Iter 75:** ` homemade ice cream sundae.\nSolution: Pour 1/2 cup of ice cream into a`
- **Iter 100:** ` 1/2 cup of ice cream mold.<|endoftext|>Goal: How to make a homemade ice cream`

#### `scattered_pulse_stateless` (first_repeat=9, period=2, tail20_div=0.107)

- **Iter 0:** `At the edge of the quiet silver forest, a strange blue pulse of light began to rhythmically echo across the dark valley`
- **Iter 1:** `. The sound was so loud that it almost drowned out the sound of the forest floor below. The`
- **Iter 2:** ` sound of the forest floor was so loud that it almost drowned out the sound of the forest floor below`
- **Iter 3:** ` . \n<|endoftext|> The forest floor was so loud that it almost drowned out the sound of the forest floor`
- **Iter 5:** ` = = = = = = = = = = = = = = = = = = = =`
- **Iter 10:** ` = 100000000000000000`
- **Iter 20:** ` = 100000000000000000`
- **Iter 35:** `00000000000000000000`
- **Iter 50:** ` = 100000000000000000`
- **Iter 75:** `00000000000000000000`
- **Iter 100:** ` = 100000000000000000`

#### `scattered_pulse_stateful` (first_repeat=12, period=3, tail20_div=0.043)

- **Iter 0:** `At the edge of the quiet silver forest, a strange blue pulse of light began to rhythmically echo across the dark valley`
- **Iter 1:** `. The sound was so loud that it almost drowned out the sound of the forest floor below. The`
- **Iter 2:** ` sound of the forest floor was so loud that it almost drowned out the sound of the forest floor below`
- **Iter 3:** ` . \n<|endoftext|> The forest floor was so loud that it almost drowned out the sound of the forest floor`
- **Iter 5:** ` floor . \n<|endoftext|> = = = = = = = = = = = = = = = =`
- **Iter 10:** `@ 19 @-@ 19 @-@ 19 @-@ `
- **Iter 20:** `19 @-@ 19 @-@ 19 @-@ 19`
- **Iter 35:** `19 @-@ 19 @-@ 19 @-@ 19`
- **Iter 50:** `19 @-@ 19 @-@ 19 @-@ 19`
- **Iter 75:** ` @-@ 19 @-@ 19 @-@ 19 @-`
- **Iter 100:** `@ 19 @-@ 19 @-@ 19 @-@ `

#### `scattered_mesh_stateless` (first_repeat=27, period=9, tail20_div=0.034)

- **Iter 0:** `At the edge of the quiet silver forest, a strange blue pulse of light began to rhythmically echo across the dark valley`
- **Iter 1:** `. The sound was so loud that it was almost impossible to hear the sound of the forest itself.`
- **Iter 2:** ` The sound was so loud that it was almost impossible to hear the sound of the forest itself.\n`
- **Iter 3:** `Question: What is the sound of the forest that is so loud that it is almost impossible to hear`
- **Iter 5:** ` light energy by the chlorophyll molecules. The light energy is absorbed by the chlorophyll molecules and is converted into`
- **Iter 10:** ` cell. It is the energy that powers the cell’s metabolism. ATP is the energy currency of`
- **Iter 20:** ` cell. It is the energy currency of the cell. It is the energy currency of the cell.`
- **Iter 35:** ` is the energy currency of the cell. It is the energy currency of the cell. It is the`
- **Iter 50:** ` currency of the cell. It is the energy currency of the cell. It is the energy currency of`
- **Iter 75:** ` It is the energy currency of the cell. It is the energy currency of the cell. It is`
- **Iter 100:** ` of the cell. It is the energy currency of the cell. It is the energy currency of the`

#### `scattered_mesh_stateful` (first_repeat=26, period=17, tail20_div=0.015)

- **Iter 0:** `At the edge of the quiet silver forest, a strange blue pulse of light began to rhythmically echo across the dark valley`
- **Iter 1:** `. The sound was so loud that it was almost impossible to hear the sound of the forest itself.`
- **Iter 2:** ` The sound was so loud that it was almost impossible to hear the sound of the forest itself.\n`
- **Iter 3:** `Question: What is the sound of the forest that is so loud that it is almost impossible to hear`
- **Iter 5:** ` is the capture of light energy by the chlorophyll in the thylakoid membranes. The light energy`
- **Iter 10:** ` How to make a homemade ice cream sundae.\nSolution: Pour 1/2 cup of`
- **Iter 20:** ` into a small bowl. Add 1/2 cup of milk and 1/2 cup of`
- **Iter 35:** `<|endoftext|>Goal: How to make a homemade ice cream sundae\nSolution: To make a homemade ice`
- **Iter 50:** `1 cup of chocolate chips 1 cup of chocolate chips 1 cup of chocolate chips 1 cup`
- **Iter 75:** ` of chocolate chips 1 cup of chocolate chips 1 cup of chocolate chips 1 cup of chocolate`
- **Iter 100:** ` chips 1 cup of chocolate chips 1 cup of chocolate chips 1 cup of chocolate chips `

## Latent Thoughts (`argmax logits`, `science` prompt, RMS-Matched 100× Loop)

#### `baseline_frozen` (attractor=`fixed_point`)
- **Iter 1:** ` do the float? water water?\n it water is are themselves a rigid lattice. is much dense than the water.`
- **Iter 2:** `ia,,,,,2,,,\n,,,,,t,-T-\n\n2`
- **Iter 3:** `onandonand taxpay-------------------`
- **Iter 5:** `________________________`
- **Iter 10:** `________________________`
- **Iter 20:** `________________________`
- **Iter 35:** `________________________`
- **Iter 50:** `________________________`
- **Iter 75:** `________________________`
- **Iter 100:** `________________________`

#### `scattered_dense_mlp_500k` (attractor=`fixed_point`)
- **Iter 1:** ` can the float? water water?\n ice water is are themselves a rigid lattice. is much dense than liquid water.`
- **Iter 2:** ` extraord . �â noqa,2,,, , , ,,,,t, and and- and22`
- **Iter 3:** ` L, , , , ,,--------.--..-..-`
- **Iter 5:** ` L ,,, ,,. = =_______________`
- **Iter 10:** ` L,,,, ,,,----------------`
- **Iter 20:** ` extraord , , @ @ ,  -_______________`
- **Iter 35:** ` L , , ,  , , ,...____.________`
- **Iter 50:** ` extraordian noqa , , , ,,-----------_-___`
- **Iter 75:** ` L is land ----._______________`
- **Iter 100:** `________________________`

#### `scattered_pulse_stateless` (attractor=`fixed_point`)
- **Iter 1:** ` the the float? water water?\n it water is are themselves a rigid lattice. is much dense than liquid water.`
- **Iter 2:** ` affili,, = , , =  , , , , . . . .t . . .n . =t`
- **Iter 3:** ` L,, is -.-------__________`
- **Iter 5:** ` strugg,,,,.__. , , ,,.._________`
- **Iter 10:** ` noqaâ =,,,,,,,,,,,,,,,,,,,,,`
- **Iter 20:** ` extraord, = =-----_-_-__-_--_____`
- **Iter 35:** ` L L  , , the N Mond ancest , , , The , , , , , , , , , , ,`
- **Iter 50:** `ononand---------------------`
- **Iter 75:** `________________________`
- **Iter 100:** `________________________`

#### `scattered_pulse_stateful` (attractor=`fixed_point`)
- **Iter 1:** ` the the float? water water?\n it water is are themselves a rigid lattice. is much dense than liquid water.`
- **Iter 2:** ` affili,, is , ,T . , , , , , . . .t . . .n . .T`
- **Iter 3:** ` L,, is  = =-------__________`
- **Iter 5:** ` L,,. ,,.. , , , , ,,..________`
- **Iter 10:** ` extraord,, ,,,, =---_____________`
- **Iter 20:** ` L �,,,,,-----------------`
- **Iter 35:** ` H,-,----------__________`
- **Iter 50:** ` L noqaâ noqa Hu strugg extraord , , , , , , , , , , , , , , , , ,`
- **Iter 75:** `________________________`
- **Iter 100:** `________________________`

#### `scattered_mesh_stateless` (attractor=`fixed_point`)
- **Iter 1:** ` the the float? water water?\n it water is are themselves a rigid lattice. is much dense than liquid water.`
- **Iter 2:** ` strugg,, @ , , = o , , , , . . .n . . .n . =n`
- **Iter 3:** ` N,, , ,- house-----------------`
- **Iter 5:** ` spot,,, , ,---_-_____________`
- **Iter 10:** ` L  , , , , , , ,_______________`
- **Iter 20:** ` L,,,, ,---__-____________`
- **Iter 35:** ` spot ,,  , , , ,_______________`
- **Iter 50:** `________________________`
- **Iter 75:** `________________________`
- **Iter 100:** `________________________`

#### `scattered_mesh_stateful` (attractor=`fixed_point`)
- **Iter 1:** ` the the float? water water?\n it water is are themselves a rigid lattice. is much dense than liquid water.`
- **Iter 2:** ` affili,,â , , = o , , , , , . .n . . .n . = =`
- **Iter 3:** ` L,, , , =------------------`
- **Iter 5:** ` L,,,._____., ,,,.....____`
- **Iter 10:** ` L noqa spot noqa,,..________________`
- **Iter 20:** ` Lia, @ @ @ @--_______________`
- **Iter 35:** `________________________`
- **Iter 50:** `________________________`
- **Iter 75:** `________________________`
- **Iter 100:** `________________________`

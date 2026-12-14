# Coastal Patrol Auto-Beachcombing

The first release catches **shrimp, crabs (including hermit crabs), and sea urchins**. The patrol skips clawed lobsters, langoustines and shells.

## Start a patrol

1. Stand on open sand or in shallow water with both the sand and the sea in view. Move away from pier railings and rocks. Close the map and any dialogs.
2. Choose the **Coastal Auto-Beachcombing** preset or add **Coastal Patrol Auto-Beachcombing** to a flow. Make sure the tool wheel contains tongs.
3. Leave **Shoreline Patrol Direction** on **Auto Detect** or choose a direction. A clockwise patrol keeps the sea on the left. A counterclockwise patrol keeps it on the right.
4. Set **Catch Limit** and start the task. Keep the game in the foreground. By default the task stops after 20 confirmed catches. Misses do not count.

The patrol equips the tongs and approaches targets along the beach. It waits for the yellow tongs icon before catching an identified target. The icon alone cannot start a chase. After two minutes on a single target the patrol resumes.

## Review the route and catches

Open task details in the desktop client to view the **Beachcombing route**. The example below shows the initial camera heading at the top. Choose **Last 60 s** to inspect recent movement.

![Desktop task with a sample route and catch settings](../../../images/beachcombing/guide-en.png)

The legend distinguishes patrols, chases and detours. An orange marker indicates a possible stall while movement keys were down. The route estimates positions from movement inputs and changes in the ground image. It can miss steps during fast camera turns, occlusion or travel over featureless ground.

Enable **Record Beachcombing Harvest Stats** to see catches in Statistics. Set up a food shortcut in the game before enabling automatic eating. The detector follows the global DirectML setting.

## If the patrol stalls or repeats a detour

Stop the task, move to a wider patch of sand and face along the coast before restarting. When reporting an issue, include the time and exported logs. To capture more detail, enable **Save Beachcombing Diagnostic Screenshots** before reproducing the problem.

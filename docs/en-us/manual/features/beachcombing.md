# Coastal Patrol Auto-Beachcombing

The patrol catches **shrimp, crabs (including hermit crabs), sea urchins, langoustines, spiny lobsters and clawed lobsters**. It ignores shells and fish shadows.

## Start a patrol

1. Stand at the outer edge of the shallows with open water in view. Move away from pier railings and rocks. Close the map and any dialogs.
2. Choose the **Coastal Auto-Beachcombing** preset or add **Coastal Patrol Auto-Beachcombing** to a flow. Make sure the tool wheel contains tongs.
3. Leave **Shoreline Patrol Direction** on **Auto Detect** or choose a direction. A clockwise patrol keeps the sea on the left. A counterclockwise patrol keeps it on the right.
4. Set **Catch Limit** and start the task. Keep the game in the foreground. By default the task stops after 20 confirmed catches. Misses do not count.

![Beachcombing settings for catch limit, patrol direction and harvest statistics](../../../images/beachcombing/guide-en.png)

The patrol equips the tongs and follows the coastal fishing route from above. It keeps looking for seafood while walking, turning, passing piers and finding its way back to the outer edge. If it spots a target from above, it stops and raises the camera to confirm the sighting. When looking for open water at eye level, it can start chasing a confirmed target immediately.

After about five seconds of travel on a clear stretch, it stops and looks straight ahead at eye level. It scans while turning about 90° toward the flats over roughly one second. It looks left when the sea is on the right and right when the sea is on the left. The patrol pursues targets as soon as it identifies them. For langoustines and lobsters, it holds the left mouse button to sneak and waits for the yellow tongs icon before catching. If a nearby langoustine keeps facing the character without a yellow icon, the patrol takes one short step after every three seconds at rest, provided the path is clear. It stays still when a clawed lobster raises its claws.

After each confirmed catch below the limit, the character turns in place for about 1–2 seconds. Spotting a new target starts another chase immediately. Otherwise the patrol rejoins the open-water edge in the original direction. Misses do not trigger this scan. A chase ends after two minutes on one target.

## Logs and catches

The default log lists confirmed catches, the running count and why the task ended. If the last run had no recorded ending, the next run reports its last confirmed count.

Enable **Record Beachcombing Harvest Stats** to see catches in Statistics. Set up a food shortcut in the game before enabling automatic eating. The detector follows the global DirectML setting.

## If the patrol stalls or repeats a detour

Stop the task, move to the outer edge of the shallows with open water in view and face along the coast before restarting. When reporting an issue, include the time and exported logs. To capture more detail, enable **Save Beachcombing Diagnostic Screenshots** before reproducing the problem.

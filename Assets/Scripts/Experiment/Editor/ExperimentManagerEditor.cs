using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// The inspector of <see cref="ExperimentManager"/>: it writes the run's values into the recorder, InterfaceManager and
/// swarmSpawn on every change (with Undo, so one Ctrl+Z reverts all of them), shows what the run will record and fly,
/// and notes a trial number the experiment folder already has (a reminder only: a repeated number is allowed). Also
/// the menu command that adds the <c>experimentManager</c> object to a scene, which ScenicPatchCityWorldBuilder calls
/// too, so a rebuild of the scenic scenes keeps it.
/// </summary>
[CustomEditor(typeof(ExperimentManager))]
public class ExperimentManagerEditor : Editor
{
    // The repeated-trial note reads the experiment folder, and OnInspectorGUI runs on every repaint: cached per
    // participant and trial, and read again every few seconds so a run that just ended appears.
    private string repeatKey = "";
    private double repeatReadAt = double.NegativeInfinity;
    private List<string> repeatRuns = new List<string>();
    private const double RepeatRefreshSec = 3.0;
    private const int RepeatRunsShown = 3;

    public override void OnInspectorGUI()
    {
        var manager = (ExperimentManager)target;
        bool playing = EditorApplication.isPlayingOrWillChangePlaymode;
        if (playing)
        {
            EditorGUILayout.HelpBox("Set before Play. The drones spawn and the recorder names its files when Play " +
                                    "starts, so a change now has no effect.", MessageType.Info);
        }

        serializedObject.Update();
        int undoGroup = Undo.GetCurrentGroup();
        bool changed;
        using (new EditorGUI.DisabledScope(playing))
        {
            DrawPropertiesExcluding(serializedObject, "m_Script");
            changed = serializedObject.ApplyModifiedProperties();
        }
        if (changed && !playing)
        {
            foreach (UnityEngine.Object t in targets) ApplyToScene((ExperimentManager)t);
            Undo.CollapseUndoOperations(undoGroup);
        }

        EditorGUILayout.Space();
        DrawReadOut(manager, playing);
    }

    private void DrawReadOut(ExperimentManager manager, bool playing)
    {
        List<ExperimentRecorder> recorders = manager.Find<ExperimentRecorder>();
        List<InterfaceManager> interfaces = manager.Find<InterfaceManager>();
        List<swarmSpawn> spawners = manager.Find<swarmSpawn>();

        string flies = FliesText(manager);
        if (recorders.Count > 0)
        {
            EditorGUILayout.HelpBox($"Records as {Stem(manager)}_<date>_<time>.\n{flies}", MessageType.Info);
        }
        else
        {
            EditorGUILayout.HelpBox($"This scene has no ExperimentRecorder, so it records nothing. Only the condition " +
                                    $"has an effect.\n{flies}", MessageType.Info);
        }

        if (interfaces.Count == 0 || spawners.Count == 0)
        {
            EditorGUILayout.HelpBox($"This scene has no {(spawners.Count == 0 ? "swarmSpawn" : "InterfaceManager")}, so " +
                                    "the condition cannot set the drones or the display.", MessageType.Warning);
        }
        foreach (swarmSpawn spawner in spawners.Where(s => !s.IsCirclePattern))
        {
            EditorGUILayout.HelpBox($"{spawner.gameObject.name}'s swarmSpawn uses the {spawner.spawnPattern} pattern, so " +
                                    "the condition's drone count has no effect. Use a circle pattern.",
                                    MessageType.Warning);
        }

        if (!playing)
        {
            // Out of step: one of the components was edited directly. Play would set it anyway (logged); this says so
            // now, and offers to do it here.
            List<string> differences = manager.Sync(write: false);
            if (differences.Count > 0)
            {
                EditorGUILayout.HelpBox("These values differ from the condition. Play sets them, or apply them now:\n" +
                                        string.Join("\n", differences), MessageType.Warning);
                if (GUILayout.Button("Apply now"))
                {
                    int undoGroup = Undo.GetCurrentGroup();
                    ApplyToScene(manager);
                    Undo.CollapseUndoOperations(undoGroup);
                }
            }
        }

        // Out of Play only: in Play the recorder has already written this run's own session file.
        if (recorders.Count > 0 && !playing)
        {
            List<string> repeats = RepeatedRuns(manager);
            if (repeats.Count > 0)
            {
                string shown = string.Join("\n", repeats.Take(RepeatRunsShown));
                if (repeats.Count > RepeatRunsShown) shown += $"\n... and {repeats.Count - RepeatRunsShown} more";
                EditorGUILayout.HelpBox($"The experiment folder already has {repeats.Count} run(s) for this participant " +
                                        $"and trial number:\n{shown}\nThis run is still recorded. If the number is " +
                                        "wrong, correct it afterwards.", MessageType.Info);
            }
        }

        // The other values stay on the components themselves.
        foreach (GameObject host in recorders.Cast<Component>().Concat(interfaces).Concat(spawners)
                                             .Select(c => c.gameObject).Distinct())
        {
            if (GUILayout.Button($"Select {host.name} (other values)"))
            {
                Selection.activeGameObject = host;
                EditorGUIUtility.PingObject(host);
            }
        }
    }

    private static string FliesText(ExperimentManager manager)
    {
        switch (manager.condition)
        {
            case ExperimentRecorder.Condition.SingleSphere: return "1 drone, its 360 camera on the sphere.";
            case ExperimentRecorder.Condition.SingleDrone: return "1 drone on its feed screen.";
            default: return $"{manager.DroneCount} drones on the feed screens.";
        }
    }

    /// <summary>The start of the recorder's file names, as <c>ExperimentRecorder.OpenSession</c> makes it.</summary>
    private static string Stem(ExperimentManager manager)
    {
        string pid = string.IsNullOrWhiteSpace(manager.participantId)
            ? "XXXX" : manager.participantId.Trim().ToUpperInvariant();
        return $"{pid}_t{manager.trialNumber}_{manager.condition}";
    }

    /// <summary>Runs in the experiment folder (the root and every test folder) with this participant and trial
    /// number, whatever their condition, as "folder/stem".</summary>
    private List<string> RepeatedRuns(ExperimentManager manager)
    {
        string pid = string.IsNullOrWhiteSpace(manager.participantId)
            ? "XXXX" : manager.participantId.Trim().ToUpperInvariant();
        string key = $"{pid}_t{manager.trialNumber}_";
        if (key == repeatKey && EditorApplication.timeSinceStartup - repeatReadAt < RepeatRefreshSec) return repeatRuns;
        repeatKey = key;
        repeatReadAt = EditorApplication.timeSinceStartup;
        repeatRuns = new List<string>();
        try
        {
            string dir = Path.Combine(Application.persistentDataPath, "experiment");
            if (!Directory.Exists(dir)) return repeatRuns;
            const string suffix = "_session.json";
            foreach (string path in Directory.EnumerateFiles(dir, key + "*" + suffix, SearchOption.AllDirectories))
            {
                string name = Path.GetFileName(path);
                // The participant ID is matched as typed by Windows, which ignores case; keep exact matches only.
                if (!name.StartsWith(key, StringComparison.Ordinal)) continue;
                string folder = Path.GetFileName(Path.GetDirectoryName(path));
                string stem = name.Substring(0, name.Length - suffix.Length);
                repeatRuns.Add(string.Equals(Path.GetFullPath(Path.GetDirectoryName(path)), Path.GetFullPath(dir),
                                             StringComparison.OrdinalIgnoreCase) ? stem : $"{folder}/{stem}");
            }
            repeatRuns.Sort(StringComparer.Ordinal);
        }
        catch (Exception e)
        {
            // Only a reminder: an unreadable folder must never get in the way of the inspector.
            Debug.LogWarning($"ExperimentManager: could not read the experiment folder. {e.Message}");
        }
        return repeatRuns;
    }

    /// <summary>Writes the manager's values into its scene's components, recorded for Undo. The changes made.</summary>
    internal static List<string> ApplyToScene(ExperimentManager manager)
    {
        List<Component> components = manager.Targets();
        if (components.Count > 0) Undo.RecordObjects(components.ToArray(), "Experiment run values");
        List<string> changes = manager.Sync(write: true);
        foreach (Component c in components)
        {
            EditorUtility.SetDirty(c);
            PrefabUtility.RecordPrefabInstancePropertyModifications(c);
        }
        if (changes.Count > 0 && manager.gameObject.scene.IsValid())
        {
            EditorSceneManager.MarkSceneDirty(manager.gameObject.scene);
        }
        return changes;
    }

    [MenuItem("Tools/Swarm/Add experiment manager to open scene")]
    private static void AddToOpenScene()
    {
        Scene scene = SceneManager.GetActiveScene();
        string summary = AddToScene(scene, out ExperimentManager manager);
        Debug.Log($"ExperimentManagerEditor: {scene.name}: {summary}. Save the scene to keep it.", manager);
        if (manager != null)
        {
            Selection.activeGameObject = manager.gameObject;
            EditorGUIUtility.PingObject(manager.gameObject);
        }
    }

    [MenuItem("Tools/Swarm/Add experiment manager to open scene", true)]
    private static bool AddToOpenSceneValid() => !EditorApplication.isPlayingOrWillChangePlaymode;

    /// <summary>A one-line summary for a builder's log.</summary>
    public static string AddToScene(Scene scene) => AddToScene(scene, out _);

    /// <summary>
    /// Adds the <c>experimentManager</c> object at the top of <paramref name="scene"/>'s hierarchy, with the values the
    /// scene already flies: the recorder's participant, trial and condition (with no recorder, the condition read off
    /// the display mode and the drone count), and the swarm's drone count. So adding it changes nothing in a scene
    /// whose values agree. A scene that already has one keeps it. A one-line summary.
    /// </summary>
    public static string AddToScene(Scene scene, out ExperimentManager manager)
    {
        manager = scene.GetRootGameObjects()
                       .SelectMany(g => g.GetComponentsInChildren<ExperimentManager>(true))
                       .FirstOrDefault();
        if (manager != null) return $"already has {manager.gameObject.name}";

        var go = new GameObject(ExperimentManager.ObjectName);
        if (go.scene != scene) SceneManager.MoveGameObjectToScene(go, scene);
        Undo.RegisterCreatedObjectUndo(go, "Add experiment manager");
        go.transform.SetSiblingIndex(0);
        manager = go.AddComponent<ExperimentManager>();

        ExperimentRecorder recorder = manager.Find<ExperimentRecorder>().FirstOrDefault();
        InterfaceManager im = manager.Find<InterfaceManager>().FirstOrDefault();
        swarmSpawn spawner = manager.Find<swarmSpawn>().FirstOrDefault();
        if (recorder != null)
        {
            manager.participantId = recorder.participantId;
            manager.trialNumber = recorder.trialNumber;
            manager.condition = recorder.condition;
        }
        else if (im != null && im.displayMode == InterfaceManager.DisplayMode.SPHERE)
        {
            manager.condition = ExperimentRecorder.Condition.SingleSphere;
        }
        else if (spawner != null && spawner.circleDroneCount == 1)
        {
            manager.condition = ExperimentRecorder.Condition.SingleDrone;
        }
        if (spawner != null && spawner.circleDroneCount >= 2) manager.swarmDroneCount = spawner.circleDroneCount;

        List<string> changes = ApplyToScene(manager);
        EditorSceneManager.MarkSceneDirty(scene);
        return changes.Count == 0
            ? $"added {ExperimentManager.ObjectName} ({manager.condition}; values copied, nothing changed)"
            : $"added {ExperimentManager.ObjectName} ({manager.condition}); it changed {string.Join(", ", changes)}";
    }
}

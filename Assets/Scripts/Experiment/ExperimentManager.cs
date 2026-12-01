using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// The values that change for each run, in one place, on their own object (<c>experimentManager</c>): the participant,
/// the trial number and the condition. <c>gameManager</c> holds how the simulation works; this holds what the run is.
/// The condition also sets the two values that must agree with it: <see cref="InterfaceManager.displayMode"/> (SPHERE
/// for the 360 drone, else SCREENS) and <see cref="swarmSpawn.circleDroneCount"/> (<see cref="swarmDroneCount"/> for
/// the swarm, else 1).
///
/// <para>It writes them into <see cref="ExperimentRecorder"/>, <see cref="InterfaceManager"/> and
/// <see cref="swarmSpawn"/>, which keep their own fields: without this component, or with it disabled, those work
/// exactly as before. In the editor its inspector (<c>ExperimentManagerEditor</c>) writes them on every change, with
/// Undo, so the other inspectors show the same values and the scene saves them. At Play <see cref="Awake"/> writes them
/// again, before any Start, so a value changed directly on one of those components loses to this one, with a log line.
/// swarmSpawn spawns in its Start and the recorder names its files on its first Update, so both read what this wrote.
/// The probes and the bench write their own values in <c>AfterSceneLoad</c>, which runs after every Awake, so they
/// still override the scene.</para>
///
/// <para>A repeated trial number is allowed: the file name holds the date and time, so nothing is overwritten, and
/// the number is corrected afterwards. The inspector only notes it.</para>
/// </summary>
[DefaultExecutionOrder(-1000)]
[DisallowMultipleComponent]
public class ExperimentManager : MonoBehaviour
{
    /// <summary>The GameObject's name, in gameManager's style.</summary>
    public const string ObjectName = "experimentManager";

    [Header("Set before each run")]
    [Tooltip("Participant code. Convention is a 4-letter code; trimmed/upper-cased for the filename.")]
    public string participantId = "AAAA";
    [Tooltip("A repeated number is allowed: the file name holds the date and time, and the number can be corrected " +
             "afterwards.")]
    public int trialNumber = 1;
    [Tooltip("Swarm: swarmDroneCount drones on the feed screens. Single Drone: one drone on its feed screen. " +
             "360 Drone: one drone's 360 camera on a sphere round the pilot. Also sets InterfaceManager's Display " +
             "Mode and swarmSpawn's Circle Drone Count.")]
    public ExperimentRecorder.Condition condition = ExperimentRecorder.Condition.Swarm;

    [Header("Condition values (seldom changed)")]
    [Tooltip("Drones in the Swarm condition (swarmSpawn.circleDroneCount). The two single-drone conditions fly 1.")]
    [Min(2)] public int swarmDroneCount = 10;

    /// <summary>The display the condition flies: the sphere for the 360 drone, the feed screens otherwise.</summary>
    public InterfaceManager.DisplayMode DisplayMode =>
        condition == ExperimentRecorder.Condition.SingleSphere
            ? InterfaceManager.DisplayMode.SPHERE
            : InterfaceManager.DisplayMode.SCREENS;

    /// <summary>The drones the condition flies. The single drone keeps the spawn it always had (one drone on the
    /// circle pattern's ring); the 360 drone spawns at the start position whatever the count (swarmSpawn).</summary>
    public int DroneCount =>
        condition == ExperimentRecorder.Condition.Swarm ? Mathf.Max(2, swarmDroneCount) : 1;

    void Awake()
    {
        foreach (string change in Sync(write: true))
        {
            Debug.Log($"ExperimentManager: {change} (set by the condition {condition}).", this);
        }
        foreach (swarmSpawn spawner in Find<swarmSpawn>())
        {
            if (!spawner.IsCirclePattern)
            {
                Debug.LogWarning($"ExperimentManager: {spawner.gameObject.name}'s swarmSpawn uses the {spawner.spawnPattern} " +
                                 "pattern, so the condition's drone count has no effect. Use a circle pattern.", spawner);
            }
        }
    }

    /// <summary>The components this writes: every ExperimentRecorder, InterfaceManager and swarmSpawn in its scene
    /// (in Play, in every loaded scene, since SwarmManager moves gameManager to DontDestroyOnLoad).</summary>
    public List<Component> Targets()
    {
        var targets = new List<Component>();
        targets.AddRange(Find<ExperimentRecorder>());
        targets.AddRange(Find<InterfaceManager>());
        targets.AddRange(Find<swarmSpawn>());
        return targets;
    }

    /// <summary>
    /// Every value of <see cref="Targets"/> that differs from what this sets, as "object/Component.field old -> new";
    /// written when <paramref name="write"/>. The editor records Undo on <see cref="Targets"/> before it writes.
    /// </summary>
    public List<string> Sync(bool write)
    {
        var changes = new List<string>();
        foreach (ExperimentRecorder recorder in Find<ExperimentRecorder>())
        {
            if (recorder.participantId != participantId)
            {
                changes.Add($"{Label(recorder)}.participantId {recorder.participantId} -> {participantId}");
                if (write) recorder.participantId = participantId;
            }
            if (recorder.trialNumber != trialNumber)
            {
                changes.Add($"{Label(recorder)}.trialNumber {recorder.trialNumber} -> {trialNumber}");
                if (write) recorder.trialNumber = trialNumber;
            }
            if (recorder.condition != condition)
            {
                changes.Add($"{Label(recorder)}.condition {recorder.condition} -> {condition}");
                if (write) recorder.condition = condition;
            }
        }
        foreach (InterfaceManager im in Find<InterfaceManager>())
        {
            if (im.displayMode != DisplayMode)
            {
                changes.Add($"{Label(im)}.displayMode {im.displayMode} -> {DisplayMode}");
                if (write) im.displayMode = DisplayMode;
            }
        }
        foreach (swarmSpawn spawner in Find<swarmSpawn>())
        {
            if (spawner.circleDroneCount != DroneCount)
            {
                changes.Add($"{Label(spawner)}.circleDroneCount {spawner.circleDroneCount} -> {DroneCount}");
                if (write) spawner.circleDroneCount = DroneCount;
            }
        }
        return changes;
    }

    /// <summary>Every <typeparamref name="T"/> this writes, inactive ones included. Out of Play only those in this
    /// object's scene, so a second scene open beside it is left alone.</summary>
    public List<T> Find<T>() where T : Component
    {
        var found = new List<T>();
        foreach (T component in FindObjectsByType<T>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            if (Application.isPlaying || component.gameObject.scene == gameObject.scene) found.Add(component);
        }
        return found;
    }

    private static string Label(Component c) => $"{c.gameObject.name}/{c.GetType().Name}";
}

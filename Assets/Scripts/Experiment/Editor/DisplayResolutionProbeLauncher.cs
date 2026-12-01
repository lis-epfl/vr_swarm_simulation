using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>Batchmode entry for <see cref="DisplayResolutionProbe"/>: opens DISPLAY_RES_SCENE (default
/// ScenicPatchCityWorld) and enters Play; the probe exits the editor when it is done.</summary>
public static class DisplayResolutionProbeLauncher
{
    public const string SceneEnv = "DISPLAY_RES_SCENE";

    public static void Run()
    {
        if (string.IsNullOrEmpty(System.Environment.GetEnvironmentVariable(DisplayResolutionProbe.OutEnv)))
        {
            Debug.LogError($"DisplayResolutionProbeLauncher: set {DisplayResolutionProbe.OutEnv} to the output folder.");
            EditorApplication.Exit(2);
            return;
        }
        string scene = System.Environment.GetEnvironmentVariable(SceneEnv);
        if (string.IsNullOrEmpty(scene)) scene = "Assets/Scenes/ScenicPatchCityWorld.unity";
        EditorSceneManager.OpenScene(scene, OpenSceneMode.Single);
        EditorApplication.EnterPlaymode();
    }
}

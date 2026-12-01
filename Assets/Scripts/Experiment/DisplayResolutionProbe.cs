using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

/// <summary>
/// How much of the city's detail each single-view display delivers to the eye buffer (2026-11-26): the one-drone feed
/// screen (OUTER_CIRCLE at its scene scale) and the 360 sphere at each preset, both seen through a stand-in for a
/// Quest Pro eye (an asymmetric projection at the eye buffer's size). Run headless on a bench copy by
/// <c>DisplayResolutionProbeLauncher.Run</c>; inert unless <see cref="OutEnv"/> names an output folder.
///
/// <para>For each of a fixed set of poses in the streets (the same in every run: they depend only on the city and a
/// seed) the drone is held still and the probe saves, as PNGs, the eye's view of the display looking where the drone's
/// camera looks, a supersampled reference render of the city from where the display's picture was taken, and direct
/// renders at known densities (the calibration a script compares against). Every camera's matrices go into
/// <c>poses.json</c>, so <c>display_resolution.py</c> (beside this file) can map each eye pixel back to the world direction it
/// shows and measure how many pixels per world degree the display delivers. The walkers are hidden, since they move
/// between renders; the buildings, ground and street furniture stay.</para>
///
/// <para>Environment: <see cref="ModeEnv"/> <c>screens</c> (one drone, its feed screen) or <c>sphere</c>
/// (SingleSphere, every preset); <see cref="EyeEnv"/> <c>"w,h,tanL,tanR,tanD,tanU"</c> (default 2160 x 2224 and an
/// estimate of the Quest Pro's left-eye tangents, which the recorder now logs from the headset);
/// <see cref="EyeScalesEnv"/> the eye-buffer scales to render (default "1,1.3"); <see cref="PosesEnv"/> the pose
/// count (default 8).</para>
/// </summary>
public class DisplayResolutionProbe : MonoBehaviour
{
    public const string OutEnv = "DISPLAY_RES_OUT";
    public const string ModeEnv = "DISPLAY_RES_MODE";
    public const string EyeEnv = "DISPLAY_RES_EYE";
    public const string EyeScalesEnv = "DISPLAY_RES_EYESCALES";
    public const string PosesEnv = "DISPLAY_RES_POSES";
    public const string StreamsEnv = "DISPLAY_RES_STREAMS";   // sphere mode: Custom stream widths to measure too
    public const string PresetsEnv = "DISPLAY_RES_PRESETS";   // sphere mode: "none" skips the named presets
    public const string ScreenScalesEnv = "DISPLAY_RES_SCREENSCALES";   // screens mode: the sizes to show the feed at

    const float RefFovDeg = 30f;      // the reference and the direct renders: 30 deg square about the camera's axis
    const int RefSize = 4096;         // ~136 px/deg at the centre; the analysis box-filters it 2x
    static readonly float[] DirectPxPerDeg = { 8f, 10f, 12f, 14f, 16f, 18f, 20f, 22f, 26f, 30f };

    static string outDir;
    static bool sphereMode;
    readonly StringBuilder json = new StringBuilder();
    bool firstRecord = true;
    int eyeW = 2160, eyeH = 2224;
    float tanL = -1.376f, tanR = 0.900f, tanD = -1.192f, tanU = 1.111f;   // 54 / 42 / 50 / 48 deg, an estimate
    float[] eyeScales = { 1f, 1.3f };

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Boot()
    {
        outDir = Environment.GetEnvironmentVariable(OutEnv);
        if (string.IsNullOrEmpty(outDir)) return;
        Directory.CreateDirectory(outDir);
        if (Environment.GetEnvironmentVariable(ModeEnv) == "scalecheck")
        {
            // The scene as authored (bar the RC socket): what size are the feed screens once Play has settled?
            foreach (var c in FindObjectsOfType<UDPReceiverManager>(true)) c.enabled = false;
            new GameObject("DisplayResolutionProbe").AddComponent<DisplayResolutionProbe>().scaleCheck = true;
            return;
        }
        foreach (var c in FindObjectsOfType<PyUniSharingFast>(true)) c.enabled = false;
        foreach (var c in FindObjectsOfType<UDPReceiverManager>(true)) c.enabled = false;
        foreach (var c in FindObjectsOfType<ImageSharing>(true)) c.enabled = false;
        foreach (var c in FindObjectsOfType<ExperimentRecorder>(true)) c.enabled = false;
        foreach (var cam in FindObjectsOfType<Camera>(true)) cam.enabled = false;

        sphereMode = Environment.GetEnvironmentVariable(ModeEnv) == "sphere";
        InterfaceManager im = FindObjectOfType<InterfaceManager>();
        if (im != null)
        {
            im.displayMode = sphereMode ? InterfaceManager.DisplayMode.SPHERE : InterfaceManager.DisplayMode.SCREENS;
        }
        swarmSpawn spawner = FindObjectOfType<swarmSpawn>();
        if (spawner != null && !sphereMode)
        {
            // One drone, as the SingleDrone condition flies: its one feed screen, placed as OUTER_CIRCLE.
            spawner.circleDroneCount = 1;
            spawner.dronesAlongX = 1;
            spawner.dronesAlongZ = 1;
        }
        new GameObject("DisplayResolutionProbe").AddComponent<DisplayResolutionProbe>();
    }

    static float Env(string s, float d) =>
        float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) ? v : d;

    bool scaleCheck;

    /// <summary>Every feed screen's size over the first 15 s of Play, against the scale ScreenSpawn holds.</summary>
    IEnumerator ScaleCheck()
    {
        var sb = new StringBuilder("t;screens;ssScale;imScale;localScales\n");
        ScreenSpawn ss = FindObjectOfType<ScreenSpawn>();
        InterfaceManager im = FindObjectOfType<InterfaceManager>();
        float t0 = Time.realtimeSinceStartup;
        while (Time.realtimeSinceStartup - t0 < 15f)
        {
            yield return new WaitForSecondsRealtime(1f);
            var shown = ss != null ? ss.Screens.Where(s => s != null).ToList() : new List<GameObject>();
            string scales = string.Join(" ", shown.Select(s => $"{s.transform.localScale.x:F3}x{s.transform.localScale.y:F3}" +
                                                               (s.activeInHierarchy ? "" : "(off)")));
            sb.Append($"{Time.realtimeSinceStartup - t0:F0};{shown.Count};{(ss != null ? ss.scale : -1f):F3};" +
                      $"{(im != null ? im.scale : -1f):F3};{scales}\n");
        }
        File.WriteAllText(Path.Combine(outDir, "scalecheck.csv"), sb.ToString());
        Log(sb.ToString());
        Exit(0);
    }

    IEnumerator Start()
    {
        if (scaleCheck)
        {
            yield return ScaleCheck();
            yield break;
        }
        string eye = Environment.GetEnvironmentVariable(EyeEnv);
        if (!string.IsNullOrEmpty(eye))
        {
            string[] p = eye.Split(',');
            eyeW = (int)Env(p[0], eyeW); eyeH = (int)Env(p[1], eyeH);
            tanL = Env(p[2], tanL); tanR = Env(p[3], tanR); tanD = Env(p[4], tanD); tanU = Env(p[5], tanU);
        }
        string scales = Environment.GetEnvironmentVariable(EyeScalesEnv);
        if (!string.IsNullOrEmpty(scales)) eyeScales = scales.Split(',').Select(s => Env(s, 1f)).ToArray();
        int nPoses = (int)Env(Environment.GetEnvironmentVariable(PosesEnv), 8);
        string screenScaleList = Environment.GetEnvironmentVariable(ScreenScalesEnv);
        if (!string.IsNullOrEmpty(screenScaleList)) screenScales = screenScaleList.Split(',').Select(s => Env(s, 1f)).ToArray();

        Time.maximumDeltaTime = 0.1f;
        for (int i = 0; i < 30; i++) yield return null;
        yield return new WaitForSecondsRealtime(3f);
        foreach (var cam in FindObjectsOfType<Camera>(true))
        {
            if (cam.GetComponent<FPVCameraScript>() == null && cam.name != "Camera360") cam.enabled = false;
        }
        // Walkers move between the reference and the display's own render, and the start line tints the city; neither
        // is what is measured.
        foreach (var g in FindObjectsOfType<WalkerGroundShadows>(true)) g.enabled = false;
        foreach (var w in FindObjectsOfType<WalkerPatrol>(true)) w.gameObject.SetActive(false);
        foreach (var s in FindObjectsOfType<StartLine>(true)) s.gameObject.SetActive(false);

        swarmSpawn spawner = FindObjectOfType<swarmSpawn>();
        if (spawner == null || spawner.swarm.Count != 1)
        {
            Fail($"expected one drone, found {(spawner == null ? "no spawner" : spawner.swarm.Count.ToString())}");
            yield break;
        }
        GameObject drone = spawner.swarm[0];
        Transform body = drone.transform.Find("DroneParent");
        Rigidbody rb = body.GetComponent<Rigidbody>();
        Transform fpvT = drone.transform.Find("FPV");
        Camera fpv = fpvT.GetComponent<Camera>();
        FPVCameraScript fpvScript = fpvT.GetComponent<FPVCameraScript>();
        rb.isKinematic = true;

        List<(Vector3 pos, float yaw)> poses = PickPoses(nPoses);
        Log($"{poses.Count} poses; eye {eyeW}x{eyeH} tangents L {tanL} R {tanR} D {tanD} U {tanU}; scales " +
            string.Join(",", eyeScales) + $"; mode {(sphereMode ? "sphere" : "screens")}");

        json.Append("{\"mode\":\"").Append(sphereMode ? "sphere" : "screens").Append("\",");
        json.Append($"\"eye\":{{\"w\":{eyeW},\"h\":{eyeH},\"tan\":[{F(tanL)},{F(tanR)},{F(tanD)},{F(tanU)}]}},");
        json.Append($"\"refFovDeg\":{F(RefFovDeg)},\"refSize\":{RefSize},\"records\":[");

        if (sphereMode)
        {
            Sphere360Display sd = Sphere360Display.Instance;
            if (sd == null || !Sphere360Display.Active)
            {
                Fail("the sphere is not active");
                yield break;
            }
            // The named presets, then any Custom stream widths asked for (a 4096 cube, as MatchedToFeeds), each labelled
            // Stream<width>. DISPLAY_RES_PRESETS: empty, every named preset; "none", none of them; else a comma list
            // of preset names.
            var arms = new List<(Sphere360Display.Preset preset, int width)>();
            string presetList = Environment.GetEnvironmentVariable(PresetsEnv);
            if (string.IsNullOrEmpty(presetList))
            {
                foreach (Sphere360Display.Preset p in Enum.GetValues(typeof(Sphere360Display.Preset)))
                {
                    if (p != Sphere360Display.Preset.Custom) arms.Add((p, 0));
                }
            }
            else if (presetList != "none")
            {
                foreach (string name in presetList.Split(','))
                {
                    arms.Add(((Sphere360Display.Preset)Enum.Parse(typeof(Sphere360Display.Preset), name.Trim()), 0));
                }
            }
            string widths = Environment.GetEnvironmentVariable(StreamsEnv);
            if (!string.IsNullOrEmpty(widths))
            {
                foreach (string w in widths.Split(',')) arms.Add((Sphere360Display.Preset.Custom, (int)Env(w, 0)));
            }
            foreach (var (preset, width) in arms)
            {
                if (preset == Sphere360Display.Preset.Custom)
                {
                    sd.Config.cubeSize = Sphere360Display.CubeSize.Px4096;
                    sd.Config.streamWidth = width;
                }
                sd.Config.preset = preset;
                yield return null;
                yield return null;
                GameObject label = GameObject.Find("Sphere360Label");
                float until = Time.realtimeSinceStartup + 10f;
                while (label != null && label.activeSelf && Time.realtimeSinceStartup < until) yield return null;
                for (int i = 0; i < poses.Count; i++)
                {
                    yield return Place(body, rb, poses[i]);
                    long r0 = sd.Refreshes;
                    float limit = Time.realtimeSinceStartup + 10f;
                    while (sd.Refreshes < r0 + 3 && Time.realtimeSinceStartup < limit) yield return null;
                    yield return null;
                    CaptureSphere(sd, fpvT, fpvScript, i, width > 0 ? $"Stream{width}" : preset.ToString(), sd.CubeEdge,
                                  sd.StreamWidth);
                }
            }
        }
        else
        {
            ScreenSpawn ss = FindObjectOfType<ScreenSpawn>();
            GameObject arena = GameObject.FindGameObjectWithTag("Arena");
            for (int i = 0; i < poses.Count; i++)
            {
                yield return Place(body, rb, poses[i]);
                GameObject screen = ss != null ? ss.Screens.FirstOrDefault(s => s != null && s.activeInHierarchy) : null;
                if (screen == null || arena == null)
                {
                    Fail($"no active feed screen ({(ss == null ? "no ScreenSpawn" : ss.Screens.Count + " screens")}) " +
                         $"or no arena");
                    yield break;
                }
                yield return null;
                CaptureScreen(screen, arena.transform.position, fpv, fpvScript, i, ss.scale);
            }
        }
        json.Append("]}");
        File.WriteAllText(Path.Combine(outDir, "poses.json"), json.ToString());
        Log("done");
        Exit(0);
    }

    /// <summary>Points in the streets (no building within 7 m), 8 or 20 m up, facing a building 25-200 m off.</summary>
    List<(Vector3, float)> PickPoses(int n)
    {
        int obstacle = LayerMask.GetMask("Obstacle");
        Bounds city = new Bounds();
        bool any = false;
        foreach (Collider c in FindObjectsOfType<Collider>())
        {
            if (c.gameObject.layer != LayerMask.NameToLayer("Obstacle")) continue;
            if (!any) { city = c.bounds; any = true; }
            else city.Encapsulate(c.bounds);
        }
        var rng = new System.Random(20261126);
        var poses = new List<(Vector3, float)>();
        for (int tries = 0; tries < 20000 && poses.Count < n; tries++)
        {
            float x = Mathf.Lerp(city.min.x + 60f, city.max.x - 60f, (float)rng.NextDouble());
            float z = Mathf.Lerp(city.min.z + 60f, city.max.z - 60f, (float)rng.NextDouble());
            float y = poses.Count % 2 == 0 ? 8f : 20f;
            float yaw = (float)rng.NextDouble() * 360f;
            Vector3 p = new Vector3(x, y, z);
            if (Physics.CheckSphere(p, 7f, obstacle)) continue;
            Vector3 fwd = Quaternion.Euler(0f, yaw, 0f) * Vector3.forward;
            if (!Physics.Raycast(p, fwd, out RaycastHit hit, 200f, obstacle) || hit.distance < 25f) continue;
            poses.Add((p, yaw));
        }
        return poses;
    }

    IEnumerator Place(Transform body, Rigidbody rb, (Vector3 pos, float yaw) pose)
    {
        Quaternion rot = Quaternion.Euler(0f, pose.yaw, 0f);
        rb.position = pose.pos;
        rb.rotation = rot;
        body.SetPositionAndRotation(pose.pos, rot);
        // The FPV camera eases onto the body, and the sphere's camera is interpolated a physics step behind.
        float until = Time.realtimeSinceStartup + 2.5f;
        while (Time.realtimeSinceStartup < until)
        {
            rb.position = pose.pos;
            rb.rotation = rot;
            yield return null;
        }
    }

    void CaptureScreen(GameObject screen, Vector3 eyePos, Camera fpv, FPVCameraScript fpvScript, int i, float scale)
    {
        // The feed and the reference in the same frame, from the same pose.
        fpvScript.SetOwnBodyHidden(true);
        fpv.Render();
        Camera reference = MakeReference(fpv, fpv.transform.position, fpv.transform.rotation);
        RenderTexture refRt = RenderTo(reference, RefSize, RefSize, 1, true);
        string tag = $"screens_p{i}";
        Save(refRt, $"{tag}_ref.png");
        string directs = RenderDirects(reference, tag);
        fpvScript.SetOwnBodyHidden(false);

        Material m = screen.GetComponent<Renderer>().sharedMaterial;
        var feed = m.mainTexture as RenderTexture;
        Vector3 asFound = screen.transform.localScale;
        // The same feed on the screen at each size asked for: the size ScreenSpawn leaves it at (see the scale check)
        // and the ones it should have.
        foreach (float s in screenScales)
        {
            screen.transform.localScale = new Vector3(asFound.x / asFound.y, 1f, 1f) * s;
            string stag = $"{tag}_s{s:F2}";
            Rec($"\"tag\":\"{tag}\",\"eyeTag\":\"{stag}\",\"pose\":{i},\"display\":\"screen\",\"scale\":{F(s)}," +
                $"\"scaleAsFound\":{F(asFound.y)},\"ssScale\":{F(scale)}," +
                $"\"feed\":[{(feed != null ? feed.width : 0)},{(feed != null ? feed.height : 0)}]," +
                $"\"feedIsTarget\":{(feed != null && feed == fpv.targetTexture ? "true" : "false")}," +
                $"\"texST\":[{F(m.mainTextureScale.x)},{F(m.mainTextureScale.y)},{F(m.mainTextureOffset.x)},{F(m.mainTextureOffset.y)}]," +
                $"\"screenL2W\":{M(screen.transform.localToWorldMatrix)}," +
                $"\"eyeDistance\":{F((screen.transform.position - eyePos).magnitude)}," +
                $"\"fpvW2C\":{M(fpv.worldToCameraMatrix)},\"fpvP\":{M(fpv.projectionMatrix)}," +
                $"\"refW2C\":{M(reference.worldToCameraMatrix)},\"refP\":{M(reference.projectionMatrix)}," +
                directs + "," +
                RenderEyes(screen.layer, eyePos, Quaternion.LookRotation(screen.transform.position - eyePos), stag));
            directs = "\"directs\":[]";   // the calibration once per pose
        }
        screen.transform.localScale = asFound;
        Destroy(reference.gameObject);
        refRt.Release();
    }

    float[] screenScales = { 1f, 1.15f, 1.3f };
    readonly HashSet<int> directsDone = new HashSet<int>();

    void CaptureSphere(Sphere360Display sd, Transform fpvT, FPVCameraScript fpvScript, int i, string preset, int cube,
                       int stream)
    {
        GameObject sphere = GameObject.Find("Sphere360");
        Camera cubeCam = GameObject.Find("Camera360").GetComponent<Camera>();
        // The city as a camera at the cube's position sees it along the drone camera's axis, and the eye looking at
        // that direction on the sphere: a city direction is shown at the display direction turned by sphereYaw.
        Quaternion cityRot = fpvT.rotation;
        float sYaw = Sphere360Display.SphereYawDegrees;
        fpvScript.SetOwnBodyHidden(true);
        Camera reference = MakeReference(cubeCam, sd.LastRenderPosition, cityRot);
        RenderTexture refRt = RenderTo(reference, RefSize, RefSize, 1, true);
        string tag = $"sphere_{preset}_p{i}";
        Save(refRt, $"{tag}_ref.png");
        string directs = directsDone.Add(i) ? RenderDirects(reference, tag) : "\"directs\":[]";   // once per pose
        fpvScript.SetOwnBodyHidden(false);
        Quaternion eyeRot = Quaternion.Euler(0f, sYaw, 0f) * cityRot;
        Rec($"\"tag\":\"{tag}\",\"pose\":{i},\"display\":\"sphere\",\"preset\":\"{preset}\",\"cube\":{cube}," +
            $"\"stream\":{stream},\"sphereYaw\":{F(sYaw)}," +
            $"\"refW2C\":{M(reference.worldToCameraMatrix)},\"refP\":{M(reference.projectionMatrix)}," +
            directs + "," + RenderEyes(sphere.layer, sphere.transform.position, eyeRot, tag));
        Destroy(reference.gameObject);
        refRt.Release();
    }

    Camera MakeReference(Camera from, Vector3 pos, Quaternion rot)
    {
        Camera c = new GameObject("DisplayResReference").AddComponent<Camera>();
        c.CopyFrom(from);
        c.enabled = false;
        c.targetTexture = null;
        c.fieldOfView = RefFovDeg;
        c.aspect = 1f;
        c.allowMSAA = false;
        c.allowHDR = false;
        c.transform.SetPositionAndRotation(pos, rot);
        if (CityLighting.Active != null) CityLighting.Active.Include(c);
        return c;
    }

    /// <summary>The city direct at known pixel densities straight ahead, 30 deg square, 2x MSAA as an eye buffer.</summary>
    string RenderDirects(Camera reference, string tag)
    {
        var parts = new List<string>();
        foreach (float ppd in DirectPxPerDeg)
        {
            int n = Mathf.RoundToInt(ppd * 2f * Mathf.Tan(RefFovDeg / 2f * Mathf.Deg2Rad) / Mathf.Deg2Rad);
            RenderTexture rt = RenderTo(reference, n, n, 1, true);
            Save(rt, $"{tag}_direct{ppd:F0}.png");
            rt.Release();
            parts.Add($"{{\"ppd\":{F(ppd)},\"size\":{n},\"file\":\"{tag}_direct{ppd:F0}.png\"}}");
        }
        return "\"directs\":[" + string.Join(",", parts) + "]";
    }

    string RenderEyes(int layer, Vector3 pos, Quaternion rot, string tag)
    {
        var parts = new List<string>();
        foreach (float k in eyeScales)
        {
            int w = Mathf.RoundToInt(eyeW * k), h = Mathf.RoundToInt(eyeH * k);
            Camera eye = new GameObject("DisplayResEye").AddComponent<Camera>();
            eye.enabled = false;
            eye.cullingMask = 1 << layer;
            eye.clearFlags = CameraClearFlags.SolidColor;
            eye.backgroundColor = Color.black;
            eye.allowHDR = false;
            eye.nearClipPlane = 0.05f;
            eye.farClipPlane = 100f;
            eye.transform.SetPositionAndRotation(pos, rot);
            float n = eye.nearClipPlane;
            eye.projectionMatrix = Matrix4x4.Frustum(tanL * n, tanR * n, tanD * n, tanU * n, n, eye.farClipPlane);
            RenderTexture rt = RenderTo(eye, w, h, 2, false);
            string file = $"{tag}_eye{k:F2}.png";
            Save(rt, file);
            rt.Release();
            parts.Add($"{{\"scale\":{F(k)},\"w\":{w},\"h\":{h},\"file\":\"{file}\"," +
                      $"\"W2C\":{M(eye.worldToCameraMatrix)},\"P\":{M(eye.projectionMatrix)}}}");
            Destroy(eye.gameObject);
        }
        return "\"eyes\":[" + string.Join(",", parts) + "]";
    }

    static RenderTexture RenderTo(Camera cam, int w, int h, int msaa, bool cityDepth)
    {
        var desc = new RenderTextureDescriptor(w, h, RenderTextureFormat.ARGB32, 24)
        {
            sRGB = true,
            msaaSamples = msaa,
            useMipMap = false,
        };
        if (cityDepth && CityLighting.Active != null) desc.depthStencilFormat = CityLighting.FeedDepthFormat;
        var rt = new RenderTexture(desc);
        rt.Create();
        cam.targetTexture = rt;
        cam.Render();
        cam.targetTexture = null;
        return rt;
    }

    static void Save(RenderTexture rt, string file)
    {
        RenderTexture previous = RenderTexture.active;
        RenderTexture.active = rt;
        var tex = new Texture2D(rt.width, rt.height, TextureFormat.RGBA32, false);
        tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0);
        tex.Apply();
        RenderTexture.active = previous;
        File.WriteAllBytes(Path.Combine(outDir, file), tex.EncodeToPNG());
        Destroy(tex);
    }

    void Rec(string body)
    {
        if (!firstRecord) json.Append(',');
        firstRecord = false;
        json.Append('{').Append(body).Append('}');
        Log($"captured {body.Substring(0, Math.Min(60, body.Length))}");
    }

    static string F(float v) => v.ToString("R", CultureInfo.InvariantCulture);

    static string M(Matrix4x4 m)
    {
        var v = new float[16];
        for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) v[r * 4 + c] = m[r, c];
        return "[" + string.Join(",", v.Select(F)) + "]";
    }

    static void Log(string s) => Debug.Log("[DisplayRes] " + s);

    void Fail(string why)
    {
        Debug.LogError("[DisplayRes] FAIL " + why);
        File.WriteAllText(Path.Combine(outDir, "error.txt"), why);
        Exit(1);
    }

    static void Exit(int code)
    {
#if UNITY_EDITOR
        UnityEditor.EditorApplication.Exit(code);
#else
        Application.Quit(code);
#endif
    }
}

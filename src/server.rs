//! 画面とやり取りするサーバー。1本の映像(または撮影中の録画)を受け持つ。
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use axum::body::{Body, Bytes};
use axum::extract::{Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha1::{Digest, Sha1};
use tower::ServiceExt;
use tower_http::services::ServeFile;

use crate::analyze::{Detect, Numbers, watch};
use crate::ball::Found;
use crate::compile::compile;
use crate::derive::{Derived, derive};
use crate::geometry::{Box4, M3, Rim, fit_homography, hoops, inverse, landmarks};
use crate::image::Image;
use crate::live::{self, Growing, Watch};
use crate::motion::Motion;
use crate::num::{P, round};
use crate::report::KINDS;
use crate::stitch::keep_teams;
use crate::tactics::Attack;
use crate::track::{Analysed, Paths, Track};
use crate::video::Media;
use crate::{edits, flight, report, scout};

const PAGE: &str = include_str!("../static/index.html");

/// 保存する内容
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct Project {
    image: Vec<P>,
    court: Vec<P>,
    /// 3x3のハーフコート
    half: bool,
    result: Option<Arc<Value>>,
    /// 撮影したときの映像の大きさ
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<(u32, u32)>,
}

#[derive(Clone, Default, Serialize)]
struct Job {
    running: bool,
    live: bool,
    progress: f64,
    error: Option<String>,
    updates: usize,
    until: f64,
}

#[derive(Default)]
struct Inner {
    video: Option<PathBuf>, // 撮影を始めるまでは None
    store: Option<PathBuf>,
    size: Option<P>,
    project: Project,
    job: Job,
    memo: Option<(Arc<Value>, bool, Arc<Derived>)>, // 最後に求めた (結果, ハーフコートか, スタッツなど)
    source: Option<Growing>,                        // 撮影中の録画
    history: Vec<Arc<Value>>,                       // 元に戻す用。起動中だけ保持する
}

/// 起動のしかたで決まること
pub struct Setup {
    /// data と recordings を置く場所
    pub root: PathBuf,
    /// ブラウザーのカメラで撮影しながら解析する
    pub filming: bool,
    /// 他の端末からも開けるようにしたときだけ使う
    pub password: Option<String>,
    pub secure: bool,
    pub media: Media,
    /// 人とボールを見つけるモデルを読み込む
    pub detect: fn() -> Result<Box<dyn Detect>>,
    /// 背番号を読むモデルを読み込む
    pub numbers: fn() -> Result<Box<dyn Numbers>>,
}

pub struct App {
    setup: Setup,
    inner: Mutex<Inner>,
    detector: OnceLock<Result<Shared, String>>,
    cutting: Mutex<()>, // 動画の書き出しは1つずつ
}

/// 読み込みに時間がかかるので、検出器は使い回す
#[derive(Clone)]
struct Shared(Arc<Mutex<Box<dyn Detect>>>);

impl Detect for Shared {
    fn find(&mut self, image: &Image) -> Result<(Vec<Box4>, Vec<Found>)> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).find(image)
    }

    fn close(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).close()
    }
}

/// 画面に出す失敗
struct Fail(StatusCode, Value);
type Reply<T = Response> = std::result::Result<T, Fail>;

fn fail<T>(status: u16, why: impl ToString) -> Reply<T> {
    Err(Fail(StatusCode::from_u16(status).unwrap(), Value::String(why.to_string())))
}

impl IntoResponse for Fail {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "detail": self.1 }))).into_response()
    }
}

/// 入力が原因の失敗
impl From<anyhow::Error> for Fail {
    fn from(e: anyhow::Error) -> Self {
        Fail(StatusCode::BAD_REQUEST, Value::String(e.to_string()))
    }
}

#[derive(Deserialize)]
struct Calibration {
    image: Vec<P>,
    court: Vec<P>,
    #[serde(default)]
    half: bool,
    size: Option<(u32, u32)>, // 撮影前だけ。カメラの映像の大きさ
}

#[derive(Serialize)]
struct Calibrated {
    error: f64,
    inverse: Option<M3>,
    hoops: Vec<Rim>,
}

#[derive(Deserialize)]
struct Analysis {
    #[serde(default = "usual")]
    detector: String,
}

fn usual() -> String {
    "rfdetr".into()
}

#[derive(Deserialize, PartialEq, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Op {
    Merge,
    Split,
    Swap,
    Update,
    Shot,
    Play,
    Type,
    Period,
    Hide,
    Undo,
}

#[derive(Deserialize, Serialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Mark {
    Made,
    Miss,
    None, // シュートではない
}

#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Hint {
    Screen,
    Lapse,
}

#[derive(Deserialize)]
struct Edit {
    op: Op,
    #[serde(default)]
    id: i64,
    #[serde(default)]
    other: i64,
    #[serde(default)]
    t: f64,
    name: Option<String>,
    team: Option<i64>, // 0, 1 = チーム / -1 = 除外
    mark: Option<Mark>,
    kind: Option<Hint>, // hide のとき、どの候補か
}

#[derive(Deserialize)]
struct Reel {
    clips: Vec<(f64, f64)>,
}

/// 映像ごとの保存先。同じ名前でも大きさが違えば別にする
fn store_for(root: &Path, video: &Path) -> Result<PathBuf> {
    let key = Sha1::digest(format!("{}:{}", video.display(), std::fs::metadata(video)?.len()));
    let key: String = key.iter().take(5).map(|b| format!("{b:02x}")).collect();
    Ok(root.join("data").join(format!("{}-{key}.json", video.file_stem().unwrap_or_default().to_string_lossy())))
}

impl Inner {
    fn save(&self) -> Result<()> {
        let Some(store) = &self.store else { return Ok(()) };
        std::fs::create_dir_all(store.parent().unwrap())?;
        let tmp = store.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(&self.project)?)?;
        Ok(std::fs::rename(tmp, store)?)
    }

    fn homography(&self) -> Result<M3> {
        Ok(fit_homography(&self.project.image, &self.project.court)?.0)
    }

    fn calibration(&mut self, media: &Media) -> Result<Option<Calibrated>> {
        if self.project.image.len() < 4 {
            return Ok(None);
        }
        let size = match (self.project.size, self.size, &self.video) {
            (Some((w, h)), ..) => (w as f64, h as f64),
            (_, Some(s), _) => s,
            (_, _, Some(v)) => *self.size.insert((media.open)(v)?.size()),
            _ => bail!("映像の大きさが分かりません"),
        };
        let (h, error) = fit_homography(&self.project.image, &self.project.court)?;
        Ok(Some(Calibrated { error, inverse: inverse(&h), hoops: hoops(&h, size, self.project.half) }))
    }

    fn derived(&mut self) -> Result<Arc<Derived>> {
        let Some(result) = self.project.result.clone() else { return Ok(Default::default()) };
        // 修正のたびに結果は新しく作られるので、同じものなら計算し直さない
        if let Some((of, half, found)) = &self.memo && Arc::ptr_eq(of, &result) && *half == self.project.half {
            return Ok(found.clone());
        }
        let found = Arc::new(derive(&Analysed::deserialize(&*result)?, self.project.half));
        self.memo = Some((result, self.project.half, found.clone()));
        Ok(found)
    }

    fn attack(&mut self, t: f64) -> Result<Attack> {
        self.derived()?.attacks.iter().find(|a| a.near(t, 0.01)).cloned().context("攻撃がありません")
    }

    /// 手で直した後の、新しい結果
    fn edited(&mut self, result: &Value, e: &Edit) -> Result<Value> {
        let mut new: Map<String, Value> = result.as_object().cloned().unwrap_or_default();
        // 攻撃に付けた印のうち、その攻撃のものだけを入れ替える
        let swap = |new: &mut Map<String, Value>, list: &str, a: &Attack, key: &str, value: &str| {
            let mut all: Vec<Value> = new.get(list).and_then(Value::as_array).cloned().unwrap_or_default();
            all.retain(|p| p["t"].as_f64().is_none_or(|t| t < a.t || t > a.end));
            if !value.is_empty() {
                all.push(json!({ "t": round((a.t + a.end) / 2.0, 3), key: value }));
            }
            new.insert(list.into(), all.into());
        };
        match e.op {
            Op::Undo => unreachable!(),
            Op::Shot => {
                let key = flight::key(e.t);
                let shot = |f: &Value| f["start"].as_f64().is_some_and(|t| flight::key(t) == key) && !f["hoop"].is_null();
                if !result["flights"].as_array().is_some_and(|f| f.iter().any(shot)) {
                    bail!("シュートがありません");
                }
                let marks = new.entry("marks").or_insert_with(|| json!({})).as_object_mut().context("保存した内容が壊れています")?;
                marks.shift_remove(&key);
                if let Some(m) = e.mark {
                    marks.insert(key, serde_json::to_value(m)?);
                }
            }
            Op::Play => {
                let name: String = e.name.as_deref().unwrap_or("").trim().chars().take(20).collect();
                swap(&mut new, "plays", &self.attack(e.t)?, "name", &name);
            }
            Op::Type => {
                let attack = self.attack(e.t)?;
                let name = e.name.as_deref().unwrap_or("");
                if !name.is_empty() && !KINDS.contains(&name) {
                    bail!("攻撃の種類がありません");
                }
                swap(&mut new, "types", &attack, "type", name);
            }
            Op::Period => {
                if e.t <= 0.0 {
                    bail!("最初のピリオドは、映像の始まりからです");
                }
                let marks: Vec<f64> = result.get("periods").map(Vec::deserialize).transpose()?.unwrap_or_default();
                new.insert("periods".into(), json!(report::periods(&marks, e.t)));
                return Ok(Value::Object(new)); // 軌跡を手で直したわけではない
            }
            Op::Hide => {
                let kind = match e.kind.context("候補の種類がありません")? {
                    Hint::Screen => "screen",
                    Hint::Lapse => "lapse",
                };
                let hidden = new.entry("hidden").or_insert_with(|| json!({})).as_object_mut().context("保存した内容が壊れています")?;
                hidden.entry(kind).or_insert_with(|| json!([])).as_array_mut().context("保存した内容が壊れています")?.push(json!(e.t));
            }
            Op::Merge | Op::Split | Op::Swap | Op::Update => {
                let mut tracks: Vec<Track> = Vec::deserialize(&result["tracks"])?;
                match e.op {
                    Op::Merge => edits::merge(&mut tracks, e.id, e.other)?,
                    Op::Split => edits::split(&mut tracks, e.id, e.t)?,
                    Op::Swap => edits::swap(&mut tracks, e.id, e.other, e.t)?,
                    _ => edits::update(&mut tracks, e.id, e.name.as_deref(), e.team)?,
                }
                new.insert("tracks".into(), serde_json::to_value(tracks)?);
            }
        }
        new.insert("edited".into(), true.into());
        Ok(Value::Object(new))
    }
}

impl App {
    /// video: 解析する映像。撮影しながら使うときは None
    pub fn new(setup: Setup, video: Option<PathBuf>) -> Result<Arc<App>> {
        let mut inner = Inner::default();
        if let Some(v) = video {
            let store = store_for(&setup.root, &v)?;
            if store.exists() {
                inner.project = serde_json::from_slice(&std::fs::read(&store)?).with_context(|| format!("保存した内容を読めません: {}", store.display()))?;
            }
            (inner.video, inner.store) = (Some(v), Some(store));
        }
        Ok(Arc::new(App { setup, inner: Mutex::new(inner), detector: OnceLock::new(), cutting: Mutex::new(()) }))
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn detector(&self) -> Result<Shared> {
        let load = || (self.setup.detect)().map(|d| Shared(Arc::new(Mutex::new(d)))).map_err(|e| format!("{e:#}"));
        self.detector.get_or_init(load).clone().map_err(|e| anyhow!(e))
    }

    /// 検出器は読み込みと最初の1回に時間がかかるので、撮影の前に済ませておく。
    pub fn prepare(&self) -> Result<()> {
        self.detector()?.find(&Image::new(1280, 720, vec![0; 1280 * 720 * 3]))?;
        Ok(())
    }

    pub fn router(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/", get(|| async { Html(PAGE) }))
            .route("/video", get(video))
            .route("/api/state", get(|s: State<Arc<App>>| act(s, App::state)))
            .route("/api/job", get(|s: State<Arc<App>>| act(s, |a| Ok(Json(a.lock().job.clone()).into_response()))))
            .route("/api/calibrate", post(|s, h: HeaderMap, b: Bytes| act(s, move |a| a.calibrate(read(&h, &b)?))))
            .route("/api/analyze", post(|s, h: HeaderMap, b: Bytes| act(s, move |a| a.analyze(read(&h, &b)?))))
            .route("/api/edit", post(|s, h: HeaderMap, b: Bytes| act(s, move |a| a.edit(read(&h, &b)?))))
            .route("/api/similar", get(|s, Query(q): Query<Similar>| act(s, move |a| a.similar(q.t))))
            .route("/api/live/start", post(|s, Query(q): Query<Start>, h: HeaderMap, b: Bytes| act(s, move |a| {
                read::<Value>(&h, &b)?;
                a.start(q.kind)
            })))
            .route("/api/live/chunk", post(chunk).layer(axum::extract::DefaultBodyLimit::max(256 << 20)))
            .route("/api/live/stop", post(|s, h: HeaderMap, b: Bytes| act(s, move |a| {
                read::<Value>(&h, &b)?;
                a.stop()
            })))
            .route("/api/reel", post(reel))
            .layer(from_fn_with_state(self.clone(), guard))
            .with_state(self.clone())
    }

    fn state(self: Arc<Self>) -> Reply {
        #[derive(Serialize)]
        struct Out<'a> {
            #[serde(flatten)]
            project: &'a Project,
            name: String,
            video: bool,
            filming: bool,
            kinds: [&'static str; KINDS.len()],
            landmarks: Vec<(&'static str, f64, f64)>,
            half_landmarks: Vec<(&'static str, f64, f64)>,
            calibration: Option<Calibrated>,
            #[serde(flatten)]
            derived: &'a Derived,
            job: &'a Job,
            undo: usize,
        }
        let mut s = self.lock();
        let (calibration, derived) = (s.calibration(&self.setup.media)?, s.derived()?);
        let name = s.video.as_ref().and_then(|v| v.file_name()).map_or("撮影の準備".into(), |n| n.to_string_lossy().into_owned());
        Ok(Json(Out {
            project: &s.project, name, video: s.video.is_some() && !s.job.live, filming: self.setup.filming, kinds: KINDS,
            landmarks: landmarks(false), half_landmarks: landmarks(true), calibration, derived: &derived, job: &s.job, undo: s.history.len(),
        }).into_response())
    }

    fn calibrate(self: Arc<Self>, c: Calibration) -> Reply {
        let mut s = self.lock();
        if s.job.running {
            return fail(409, "解析中は変更できません");
        }
        fit_homography(&c.image, &c.court)?;
        if s.video.is_none() && c.size.is_none() {
            return fail(400, "先にカメラを開いてください");
        }
        // 位置が変わるので古い結果は捨てる
        s.project = Project { image: c.image, court: c.court, half: c.half, result: None, size: c.size.or(s.project.size) };
        s.history.clear();
        s.save()?;
        Ok(Json(s.calibration(&self.setup.media)?).into_response())
    }

    fn analyze(self: Arc<Self>, a: Analysis) -> Reply {
        if !["rfdetr", "motion"].contains(&a.detector.as_str()) {
            return fail(400, "不明な検出器です");
        }
        let mut s = self.lock();
        if s.job.running {
            return fail(409, "すでに解析中です");
        }
        let Some(video) = s.video.clone() else { return fail(400, "先に撮影してください") };
        if s.project.image.len() < 4 {
            return fail(400, "先に位置合わせをしてください");
        }
        let (h, half, old) = (s.homography()?, s.project.half, s.project.result.clone());
        (s.job.running, s.job.progress, s.job.error) = (true, 0.0, None);
        let (app, reply) = (self.clone(), Json(s.job.clone()).into_response());
        std::thread::spawn(move || {
            let end = quietly(|| app.measure(&video, h, half, &a.detector, old.as_deref()));
            let mut s = app.lock();
            s.job.error = end.and_then(|result| {
                s.project.result = Some(Arc::new(result));
                s.history.clear();
                s.save()
            }).err().map(|e| format!("{e:#}"));
            s.job.running = false;
        });
        Ok(reply)
    }

    /// 映像を最初から最後まで解析する。old: 前回の結果
    fn measure(&self, path: &Path, h: M3, half: bool, detector: &str, old: Option<&Value>) -> Result<Value> {
        let detect: Box<dyn Detect> = if detector == "motion" { Box::new(Motion::new((self.setup.media.open)(path)?)?) } else { Box::new(self.detector()?) };
        let video = (self.setup.media.open)(path)?;
        let seen = watch(video, detect, Some((self.setup.numbers)()?), h, half, f64::INFINITY, Box::new(|_, _| {}), |p| self.lock().job.progress = p)?;
        let mut result = compile(&seen);
        if let Some(before) = old.and_then(|o| o.get("tracks")) {
            keep_teams(&mut result.tracks, &Vec::<Track>::deserialize(before)?);
        }
        let mut out = Map::from_iter([("detector".to_string(), json!(detector))]);
        out.extend(serde_json::to_value(result)?.as_object().cloned().unwrap_or_default());
        // 映像の時刻なので、軌跡が変わってもそのまま使える
        if let Some(p) = old.and_then(|o| o.get("periods")).filter(|p| p.as_array().is_some_and(|p| !p.is_empty())) {
            out.insert("periods".into(), p.clone());
        }
        Ok(Value::Object(out))
    }

    fn start(self: Arc<Self>, kind: Kind) -> Reply {
        let mut s = self.lock();
        if !self.setup.filming {
            return fail(400, "撮影するには --live を付けて起動してください");
        }
        if s.job.running {
            return fail(409, "すでに解析中です");
        }
        let Some((w, h)) = s.project.size.filter(|_| s.project.image.len() >= 4) else { return fail(400, "先に位置合わせをしてください") };
        let (matrix, half) = (s.homography()?, s.project.half);
        let folder = self.setup.root.join("recordings");
        std::fs::create_dir_all(&folder).map_err(anyhow::Error::from)?;
        let video = folder.join(format!("{}.{}", stamp(), if matches!(kind, Kind::Mp4) { "mp4" } else { "webm" }));
        let (source, follower) = Growing::create(&video)?;
        s.video = Some(video.clone());
        s.store = None; // 録画の大きさが決まる、撮影の終わりに保存する
        s.source = Some(source.clone());
        s.project.result = None;
        s.history.clear();
        s.job = Job { running: true, live: true, ..Default::default() };
        let (app, reply) = (self.clone(), Json(s.job.clone()).into_response());
        std::thread::spawn(move || {
            let end = quietly(|| {
                let watch = Watch { h: matrix, half, size: (w as f64, h as f64), detect: Box::new(app.detector()?), reader: Some((app.setup.numbers)()?) };
                live::follow(&source, (app.setup.media.stream)(Box::new(follower))?, watch, |(result, found, until)| {
                    let Ok(result) = serde_json::to_value(result).map(Arc::new) else { return };
                    let mut s = app.lock();
                    s.memo = Some((result.clone(), half, Arc::new(found)));
                    s.project.result = Some(result);
                    (s.job.updates, s.job.until) = (s.job.updates + 1, until);
                })
            });
            source.finish();
            let mut s = app.lock();
            let saved = store_for(&app.setup.root, &video).and_then(|store| {
                s.store = Some(store);
                s.save()
            });
            s.job.error = end.and(saved).err().map(|e| format!("{e:#}"));
            (s.job.running, s.job.live) = (false, false);
        });
        Ok(reply)
    }

    fn stop(self: Arc<Self>) -> Reply {
        let s = self.lock();
        let Some(source) = &s.source else { return fail(409, "撮影を始めていません") };
        source.finish();
        Ok(Json(&s.job).into_response())
    }

    fn similar(self: Arc<Self>, t: f64) -> Reply {
        let mut s = self.lock();
        let Some(result) = s.project.result.clone() else { return fail(400, "先に解析してください") };
        let found = s.derived()?;
        let tracks: Vec<Track> = Vec::deserialize(&result["tracks"]).map_err(anyhow::Error::from)?;
        match scout::alike(t, &Paths::new(&tracks), &found.shots, &found.attacks, s.project.half) {
            Some(all) => Ok(Json(all).into_response()),
            None => fail(400, "攻撃がありません"),
        }
    }

    fn edit(self: Arc<Self>, e: Edit) -> Reply {
        #[derive(Serialize)]
        struct Out<'a> {
            result: &'a Value,
            #[serde(flatten)]
            derived: &'a Derived,
            undo: usize,
        }
        let mut s = self.lock();
        if s.job.running {
            return fail(409, "解析中は変更できません");
        }
        let Some(result) = s.project.result.clone() else { return fail(400, "先に解析してください") };
        let new = if e.op == Op::Undo {
            s.history.pop().context("元に戻す操作がありません")?
        } else {
            let new = Arc::new(s.edited(&result, &e)?);
            s.history.push(result);
            if s.history.len() > 50 {
                s.history.remove(0);
            }
            new
        };
        s.project.result = Some(new.clone());
        s.save()?;
        Ok(Json(Out { derived: &*s.derived()?, result: &new, undo: s.history.len() }).into_response())
    }
}

/// 途中で止まっても、解析中のままにしない
fn quietly<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| Err(anyhow!("処理が途中で止まりました")))
}

/// 録画の名前に使う、今の日時
fn stamp() -> String {
    chrono::Local::now().format("%Y%m%d-%H%M%S").to_string()
}

#[derive(Deserialize)]
struct Similar {
    t: f64,
}

#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Mp4,
    Webm,
}

#[derive(Deserialize)]
struct Start {
    kind: Kind,
}

/// 他のサイトのページからは送れない形式に限って、JSONを受け取る
fn read<T: DeserializeOwned>(headers: &HeaderMap, body: &[u8]) -> Reply<T> {
    let wrong = |why: String| Fail(StatusCode::UNPROCESSABLE_ENTITY, json!([why]));
    if !is(headers, "application/json") {
        return Err(wrong("JSONで送ってください".into()));
    }
    serde_json::from_slice(body).map_err(|e| wrong(e.to_string()))
}

fn is(headers: &HeaderMap, kind: &str) -> bool {
    headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|v| v.split(';').next().unwrap().trim() == kind)
}

/// 計算や保存で待たせるので、通信とは別のスレッドで行う
async fn act(State(app): State<Arc<App>>, work: impl FnOnce(Arc<App>) -> Reply + Send + 'static) -> Response {
    match tokio::task::spawn_blocking(move || work(app)).await {
        Ok(r) => r.into_response(),
        Err(_) => fail::<()>(500, "処理が途中で止まりました").into_response(),
    }
}

async fn video(State(app): State<Arc<App>>, request: Request) -> Response {
    let Some(path) = app.lock().video.clone() else { return fail::<()>(404, "まだ撮影していません").into_response() };
    ServeFile::new(path).oneshot(request).await.into_response()
}

#[derive(Deserialize)]
struct Chunk {
    n: usize,
}

async fn chunk(app: State<Arc<App>>, Query(q): Query<Chunk>, headers: HeaderMap, body: Bytes) -> Response {
    if !is(&headers, "application/octet-stream") {
        return fail::<()>(415, "録画の形式が違います").into_response();
    }
    act(app, move |a| {
        let Some(source) = a.lock().source.clone() else { return fail(409, "撮影を始めていません") };
        match source.push(q.n, &body) {
            Ok(()) => Ok(Json(a.lock().job.clone()).into_response()),
            Err(e) => fail(409, e),
        }
    }).await
}

/// 選んだ場面をつないだ動画
async fn reel(app: State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    act(app, move |a| {
        let Reel { clips } = read(&headers, &body)?;
        let video = {
            let s = a.lock();
            s.video.clone().filter(|_| !s.job.live)
        };
        let Some(video) = video else { return fail(409, "撮影を終えてから書き出してください") };
        if clips.is_empty() || clips.len() > 300 || clips.iter().any(|&(a, b)| !(0.0 <= a && a < b && b <= a + 120.0)) {
            return fail(400, "場面の選び方が正しくありません");
        }
        let Ok(_one) = a.cutting.try_lock() else { return fail(409, "別の動画を書き出しています") };
        let out = tempfile::Builder::new().suffix(".mp4").tempfile().map_err(anyhow::Error::from)?;
        (a.setup.media.cut)(&video, &clips, out.path())?;
        // 開いたまま名前を消すので、送り終えると消える
        let file = std::fs::File::open(out.path()).map_err(anyhow::Error::from)?;
        let size = file.metadata().map_err(anyhow::Error::from)?.len();
        let body = Body::from_stream(tokio_util::io::ReaderStream::new(tokio::fs::File::from_std(file)));
        Ok(([(header::CONTENT_TYPE, "video/mp4".to_string()), (header::CONTENT_LENGTH, size.to_string())], body).into_response())
    }).await
}

/// 長さ以外は、合っている文字数が時間から分からないように比べる
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// 同じWi-Fiの他の人に見られないよう、起動時に表示したURLを開いた端末だけを通す。
async fn guard(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let Some(password) = &app.setup.password else { return next.run(request).await };
    let given = request.uri().query().into_iter().flat_map(|q| q.split('&')).find_map(|p| p.strip_prefix("key="));
    if given.is_some_and(|k| same(k, password)) {
        let secure = if app.setup.secure { "; Secure" } else { "" };
        let cookie = format!("key={password}; HttpOnly; Max-Age=86400; Path=/; SameSite=Strict{secure}");
        return (StatusCode::TEMPORARY_REDIRECT, [(header::LOCATION, "/".to_string()), (header::SET_COOKIE, cookie)]).into_response();
    }
    let cookies = request.headers().get_all(header::COOKIE).iter().filter_map(|v| v.to_str().ok());
    if !cookies.flat_map(|c| c.split(';')).filter_map(|c| c.trim().strip_prefix("key=")).any(|k| same(k, password)) {
        return (StatusCode::FORBIDDEN, "起動時に表示されたURLを開いてください").into_response();
    }
    next.run(request).await
}

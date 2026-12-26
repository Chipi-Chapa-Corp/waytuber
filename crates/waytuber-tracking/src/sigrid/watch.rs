use super::{
    body::{self, Aim, Body},
    face::{self, Marks, Place},
    hands::{self, Area, Hand},
    net::{Engine, Image},
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError, sync_channel},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const AUDIT: usize = 6;
const BETWEEN_FACES: Duration = Duration::from_millis(20);
const ERRAND_PERIOD: Duration = Duration::from_millis(100);

#[derive(Clone, Serialize, Deserialize)]
pub struct Sight {
    pub marks: Option<Marks>,
    pub body: Option<Body>,
    pub hands: [Option<Hand>; 2],
    pub news: bool,
}

struct Word<T> {
    said: Result<T>,
    last: bool,
}

pub(super) struct Worker<I, T> {
    ask: Option<SyncSender<I>>,
    answer: Receiver<Word<T>>,
    busy: bool,
    thread: Option<JoinHandle<()>>,
}

impl<I: Send + 'static, T: Send + 'static> Worker<I, T> {
    pub(super) fn new(mut work: impl FnMut(I, &dyn Fn(T)) -> Result<T> + Send + 'static) -> Self {
        let ((ask, asked), (tell, answer)) = (sync_channel::<I>(1), sync_channel(1));
        let thread = thread::spawn(move || {
            let say = |said, last| {
                let _ = tell.send(Word { said, last });
            };
            for input in asked {
                let said = work(input, &|found| say(Ok(found), false));
                say(said, true);
            }
        });
        Self { ask: Some(ask), answer, busy: false, thread: Some(thread) }
    }

    pub(super) fn busy(&self) -> bool {
        self.busy
    }

    pub(super) fn start(&mut self, input: I) {
        self.busy = true;
        let _ = self.ask.as_ref().map(|ask| ask.send(input));
    }

    pub(super) fn finish(&mut self) -> Result<T> {
        let word = self.answer.recv()?;
        self.hear(word)
    }

    fn finish_by(&mut self, until: Instant) -> Result<Option<T>> {
        match self.answer.recv_timeout(until.saturating_duration_since(Instant::now())) {
            Err(RecvTimeoutError::Timeout) => Ok(None),
            word => self.hear(word?).map(Some),
        }
    }

    pub(super) fn ready(&mut self) -> Result<Option<T>> {
        match self.answer.try_recv() {
            Err(TryRecvError::Empty) => Ok(None),
            word => self.hear(word?).map(Some),
        }
    }

    fn hear(&mut self, word: Word<T>) -> Result<T> {
        self.busy = !word.last;
        word.said
    }
}

impl<I, T> Drop for Worker<I, T> {
    fn drop(&mut self) {
        self.ask = None;
        while self.answer.recv().is_ok() {}
        let _ = self.thread.take().map(JoinHandle::join);
    }
}

type FaceWorker = Worker<(Arc<Image>, Option<Place>), face::Glance>;

struct Faces {
    idle: Vec<FaceWorker>,
    looking: VecDeque<(Arc<Image>, FaceWorker)>,
    place: Option<Place>,
}

impl Faces {
    fn new(engine: &Engine, at_once: usize, blank: &Arc<Image>) -> Result<Self> {
        let mut idle = Vec::new();
        for _ in 0..at_once {
            let mut face = face::Watcher::new(engine)?;
            face.see(blank, None)?;
            idle.push(Worker::new(move |(image, place): (Arc<Image>, _), _| face.see(&image, place)));
        }
        Ok(Self { idle, looking: VecDeque::new(), place: None })
    }

    fn show(&mut self, image: Arc<Image>) -> Result<()> {
        let mut face = self.idle.pop().context("every face net is busy")?;
        face.start((image.clone(), self.place));
        self.looking.push_back((image, face));
        Ok(())
    }

    fn tell(&mut self, until: Option<Instant>) -> Result<Option<(Arc<Image>, Option<Marks>)>> {
        let Some((image, mut face)) = self.looking.pop_front() else { return Ok(None) };
        let told = match until.filter(|_| !self.idle.is_empty()) {
            Some(until) => face.finish_by(until),
            None => face.finish().map(Some),
        };
        if matches!(told, Ok(None)) {
            self.looking.push_front((image, face));
            return Ok(None);
        }
        self.idle.push(face);
        Ok(told?.map(|glance| {
            self.place = glance.place;
            (image, glance.marks)
        }))
    }
}

struct Limbs {
    body: body::Watcher,
    finder: hands::Finder,
    hands: hands::Watcher,
    aim: Option<Aim>,
    aim_stale: usize,
    count: usize,
    owed: bool,
    last_errand: Instant,
    took: Duration,
    focal: f32,
}

enum News {
    Ready,
    Hands([Option<Hand>; 2]),
    Body(Option<Body>),
}

enum Glance {
    Expect([Area; 2]),
    Forget,
    See(Arc<Image>, Option<Marks>, Duration),
}

impl Limbs {
    fn new(engine: &Engine, focal: f32) -> Result<Self> {
        Ok(Self {
            body: body::Watcher::new(engine, focal)?,
            finder: hands::Finder::new(engine)?,
            hands: hands::Watcher::new(engine, focal)?,
            aim: None,
            aim_stale: 0,
            count: 0,
            owed: false,
            last_errand: Instant::now(),
            took: Duration::ZERO,
            focal,
        })
    }

    fn warm(&mut self, blank: &Image) -> Result<()> {
        self.body.start(blank, None)?;
        self.body.finish()?;
        self.finder.start(blank)?;
        self.finder.finish([None; 2])?;
        self.hands.warm(blank)
    }

    fn see(&mut self, image: &Image, marks: Option<&Marks>, spell: Duration, say: &dyn Fn(News)) -> Result<News> {
        let started = Instant::now();
        let alone = self.owed && self.last_errand.elapsed() > ERRAND_PERIOD;
        if !alone {
            self.hands.start(image, self.aim.as_ref())?;
            say(News::Hands(self.hands.finish()?));
        }
        if marks.is_none() {
            self.aim_stale += 1;
            if self.aim_stale > 36 {
                self.aim = None;
            }
        }
        self.owed = !alone && started.elapsed() + self.took > spell;
        if self.owed {
            return Ok(News::Body(None));
        }
        self.count += 1;
        let seek = self.count % AUDIT == 1 || self.hands.missing(self.aim.as_ref());
        let trunk = self.count.is_multiple_of(2) || alone && !seek;
        if !trunk && !seek {
            return Ok(News::Body(None));
        }
        self.last_errand = Instant::now();
        let body = if trunk {
            let face_x = marks.map(|marks| {
                let [low, high] = marks.span();
                ((low.x + high.x) * 0.5) as f32
            });
            self.body.start(image, face_x)?;
            Some(self.body.finish()?)
        } else {
            self.finder.start(image)?;
            let found = self.finder.finish(self.hands.held())?;
            self.hands.offer(found, self.aim.as_ref());
            None
        };
        self.took = self.last_errand.elapsed();
        if let (Some(body), Some(marks)) = (&body, marks) {
            self.aim = Some(body.aim(marks, self.focal));
            self.aim_stale = 0;
        }
        Ok(News::Body(body))
    }
}

pub struct Watch {
    faces: Faces,
    limbs: Worker<Glance, News>,
    body: Option<Body>,
    hands: [Option<Hand>; 2],
}

impl Watch {
    pub fn new(engine: &Engine, focal: f32, faces: usize) -> Result<Self> {
        let blank = Arc::new(Image {
            wide: 1280,
            high: 720,
            pixels: vec![0; 1280 * 720 * 3],
        });
        let faces = Faces::new(engine, faces, &blank)?;
        let mut limbs = Limbs::new(engine, focal)?;
        limbs.warm(&blank)?;
        Ok(Self {
            faces,
            limbs: Worker::new(move |glance, say| match glance {
                Glance::Expect(areas) => {
                    limbs.hands.expect(areas);
                    Ok(News::Ready)
                }
                Glance::Forget => {
                    limbs.hands.forget();
                    limbs.aim = None;
                    Ok(News::Ready)
                }
                Glance::See(image, marks, spell) => limbs.see(&image, marks.as_ref(), spell, say),
            }),
            body: None,
            hands: [None, None],
        })
    }

    pub fn expect(&mut self, areas: [Area; 2]) -> Result<()> {
        self.limbs.start(Glance::Expect(areas));
        self.limbs.finish()?;
        Ok(())
    }

    pub fn wake(&mut self) -> Result<()> {
        while self.limbs.busy() {
            self.limbs.finish()?;
        }
        self.limbs.start(Glance::Forget);
        self.limbs.finish()?;
        (self.body, self.hands) = (None, [None, None]);
        Ok(())
    }

    fn note(&mut self, news: News) -> bool {
        match news {
            News::Ready => false,
            News::Hands(hands) => {
                self.hands = hands;
                true
            }
            News::Body(body) => {
                self.body = body.or(self.body.take());
                false
            }
        }
    }

    fn sight(&mut self, marks: Option<Marks>, news: bool) -> Sight {
        Sight {
            marks,
            body: if news { self.body.take() } else { None },
            hands: self.hands.clone(),
            news,
        }
    }

    pub fn see(&mut self, image: &Arc<Image>) -> Result<Sight> {
        self.show(image.clone())?;
        let marks = self.faces.tell(None)?.and_then(|(_, marks)| marks);
        self.limbs.start(Glance::See(image.clone(), marks.clone(), Duration::MAX));
        while self.limbs.busy() {
            let news = self.limbs.finish()?;
            self.note(news);
        }
        Ok(self.sight(marks, true))
    }

    pub fn busy(&self) -> bool {
        self.limbs.busy()
    }

    pub fn show(&mut self, image: Arc<Image>) -> Result<()> {
        self.faces.show(image)
    }

    pub fn glimpse(
        &mut self,
        until: Option<Instant>,
        rival: impl FnOnce() -> Result<bool>,
    ) -> Result<Option<(Arc<Image>, Sight)>> {
        let Some((image, marks)) = self.faces.tell(until)? else { return Ok(None) };
        let mut heard = false;
        while let Some(news) = self.limbs.ready()? {
            heard |= self.note(news);
        }
        if !rival()? && !self.busy() {
            self.limbs.start(Glance::See(image.clone(), marks.clone(), BETWEEN_FACES));
        }
        Ok(Some((image, self.sight(marks, heard))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::ensure;

    #[test]
    fn a_dropped_worker_leaves_nothing_behind() {
        let held = Arc::new(());
        let kept = held.clone();
        let mut worker = Worker::new(move |(), say| {
            (0..3).for_each(|_| say(Arc::strong_count(&kept)));
            Ok(0)
        });
        worker.start(());
        drop(worker);
        assert_eq!(Arc::strong_count(&held), 1);
    }

    #[test]
    fn a_worker_goes_on_after_a_hiccup() {
        let mut worker = Worker::new(|number: i32, say| {
            say(number);
            ensure!(number != 2, "hiccup");
            Ok(number * 10)
        });
        for number in 1..=3 {
            worker.start(number);
            assert_eq!(worker.finish().unwrap(), number);
            assert!(worker.busy());
            assert_eq!(worker.finish().ok(), (number != 2).then_some(number * 10));
            assert!(!worker.busy());
        }
    }
}

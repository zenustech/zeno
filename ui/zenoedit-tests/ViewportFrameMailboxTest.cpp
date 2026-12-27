#include "viewportframemailbox.h"
#include <QCoreApplication>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QMetaObject>
#include <QObject>
#include <atomic>
#include <cstdio>
#include <thread>

static QImage image(unsigned id) {
    QImage img(8, 8, QImage::Format_ARGB32);
    img.fill(0xff000000u | id);
    return img;
}

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    QObject receiver;
    ViewportFrameMailbox mailbox;
    bool valid = true;
    auto check = [&](bool ok, const char *message) {
        if (!ok && valid)
            std::fprintf(stderr, "Viewport mailbox check failed: %s\n", message);
        valid &= ok;
    };
    unsigned delivered = 0;
    uint64_t last = 0;
    std::atomic<unsigned> queued{0};
    std::atomic<bool> queueError{false};
    auto publish = [&](unsigned i) {
        const bool recording = i % 2 == 0;
        if (!mailbox.publish(image(i), QString::number(i), QSize(i, 1080), recording))
            return;
        if (++queued != 1)
            queueError = true;
        if (!QMetaObject::invokeMethod(
                &receiver,
                [&] {
                    --queued;
                    const auto frame = mailbox.take();
                    check(bool(frame), "empty delivery");
                    if (!frame)
                        return;
                    check(frame->sequence > last, "out-of-order delivery");
                    last = frame->sequence;
                    check((frame->image.pixel(0, 0) & 0xffffffu) == last, "stale image");
                    check(frame->lodStatus == QString::number(qulonglong(last)), "stale LOD status");
                    check(frame->renderResolution == QSize(int(last), 1080), "stale resolution");
                    check(frame->recording == (last % 2 == 0), "stale recording state");
                    ++delivered;
                },
                Qt::QueuedConnection)) {
            --queued;
            queueError = true;
        }
    };

    // Block the UI while replacing the pending image and its metadata.
    check(mailbox.inputTime() == 0, "initial timestamp");
    for (unsigned i = 1; i <= 10000; ++i)
        publish(i);
    const auto blocked = mailbox.stats();
    check(blocked.pending && blocked.notifications == 1 && blocked.replaced == 9999 && blocked.delivered == 0 &&
              queued == 1,
          "blocked UI accumulated notifications");
    app.processEvents();
    check(delivered == 1 && last == 10000 && !mailbox.take(), "latest image after unblock");
    publish(10001);
    app.processEvents();
    check(delivered == 2 && last == 10001, "notification after emptying the mailbox");

    // Let Qt consume at its own rate. The delivery count depends on scheduling.
    std::atomic<bool> finished{false};
    std::thread producer([&] {
        for (unsigned i = 10002; i <= 110001; ++i) {
            mailbox.noteInput(double(i));
            publish(i);
        }
        finished = true;
    });
    QElapsedTimer deadline;
    deadline.start();
    while ((!finished || queued) && deadline.elapsed() < 10000) {
        app.processEvents(QEventLoop::AllEvents, 2);
        std::this_thread::yield();
    }
    producer.join();
    app.processEvents();
    const auto stats = mailbox.stats();
    check(!queueError && !queued, "duplicate or missed delivery");
    check(last == 110001 && stats.published == last && !stats.pending, "lost final image");
    check(stats.published == stats.delivered + stats.replaced, "inconsistent replacement counts");
    check(stats.delivered == stats.notifications && stats.delivered == delivered, "inconsistent delivery counts");
    check(mailbox.inputTime() == 110001, "stale input timestamp");
    if (!valid)
        return 1;
    std::printf("Viewport mailbox passed for %u deliveries across 110001 publications\n", delivered);
    return 0;
}

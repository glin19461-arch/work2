#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <iostream>
#include <algorithm>
#include <cmath>
using namespace std;
using namespace cv;

int hmin = 0, smin = 0, vmin = 0, hmax = 179, smax = 255, vmax = 134;

int main(int argc, char** argv)
{
    const string videoName = "2026-12-09_23-27-42_1796830062206667_0000_g1.avi";
    vector<string> candidates;
    if (argc > 1) candidates.push_back(argv[1]);
    candidates.push_back("../video/" + videoName);
    candidates.push_back("video/" + videoName);
    candidates.push_back("../../video/" + videoName);
    candidates.push_back("../video/demo.mp4");
    candidates.push_back("video/demo.mp4");
    candidates.push_back("../../video/demo.mp4");

    VideoCapture cap;
    for (const auto& p : candidates)
    {
        cap.open(p);
        if (cap.isOpened()) break;
        cap.release();
    }
    if (!cap.isOpened())
    {
        cerr << "无法打开视频，请把视频文件放到 video/ 目录下，或用命令行参数传入视频路径" << endl;
        return -1;
    }

    double fps = cap.get(CAP_PROP_FPS);
    if (fps <= 0) fps = 30.0;
    int delay = max(1, (int)(1000.0 / fps));
    double dt = 1.0 / fps;
    vector<vector<Point2f>> centerHistory;

    struct Target
    {
        Rect box;
        Point center;
        double area;
    };

    Mat frame;
    bool paused = false;
    bool quit = false;
    while (cap.read(frame))
    {
        Mat imgRange, imgHsv;
        cvtColor(frame, imgHsv, COLOR_BGR2HSV);
        inRange(imgHsv, Scalar(hmin, smin, vmin), Scalar(hmax, smax, vmax), imgRange);

        Mat imgInv;
        bitwise_not(imgRange, imgInv);

        vector<vector<Point>> contours;
        findContours(imgInv.clone(), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        vector<Target> targets;
        for (const auto& contour : contours)
        {
            double area = contourArea(contour);
            if (area < 150 || area > 1000) continue;

            Rect box = boundingRect(contour);
            Point center(box.x + box.width / 2, box.y + box.height / 2);
            targets.push_back({box, center, area});
        }

        vector<double> minDy(targets.size(), 1e9);
        for (size_t i = 0; i < targets.size(); ++i)
        {
            for (size_t j = 0; j < targets.size(); ++j)
            {
                if (i == j) continue;
                double dy = std::abs((double)targets[i].center.y - targets[j].center.y);
                if (dy < minDy[i]) minDy[i] = dy;
            }
        }
        double yThreshold = 0;
        if (!minDy.empty())
        {
            vector<double> sorted = minDy;
            sort(sorted.begin(), sorted.end());
            yThreshold = sorted[sorted.size() / 2] * 2;
        }

        vector<bool> used(targets.size(), false);
        vector<Point2f> groupCenters;
        for (size_t i = 0; i < targets.size(); ++i)
        {
            if (used[i] || minDy[i] > yThreshold) continue;

            int best = -1;
            double bestDy = yThreshold;
            for (size_t j = 0; j < targets.size(); ++j)
            {
                if (i == j || used[j]) continue;
                double dy = std::abs((double)targets[i].center.y - targets[j].center.y);
                if (dy <= bestDy)
                {
                    bestDy = dy;
                    best = (int)j;
                }
            }
            if (best < 0) continue;

            used[i] = used[best] = true;

            const Target& a = targets[i];
            const Target& b = targets[best];

            int dx = std::abs(a.center.x - b.center.x);
            if (dx < 68 || dx > 97) continue;

            Point2f p1((float)a.center.x, (float)a.center.y);
            Point2f p2((float)b.center.x, (float)b.center.y);
            Point2f dir = p2 - p1;
            float dist = (float)norm(dir);
            if (dist > 0)
            {
                Point2f u = dir / dist;
                Point2f n(-u.y, u.x);
                float plateArea = (float)((a.area + b.area) / 2.0 * 15.0);
                float halfH = plateArea / dist / 2.0f;

                Point2f tl = p1 - n * halfH;
                Point2f tr = p2 - n * halfH;
                Point2f br = p2 + n * halfH;
                Point2f bl = p1 + n * halfH;
                vector<Point> plate = {
                    Point(cvRound(tl.x), cvRound(tl.y)),
                    Point(cvRound(tr.x), cvRound(tr.y)),
                    Point(cvRound(br.x), cvRound(br.y)),
                    Point(cvRound(bl.x), cvRound(bl.y))
                };
                polylines(frame, vector<vector<Point>>{plate}, true, Scalar(0, 255, 0), 2);

                Point2f groupCenter((a.center.x + b.center.x) / 2.0f,
                                    (a.center.y + b.center.y) / 2.0f);
                groupCenters.push_back(groupCenter);

                if (centerHistory.size() == 5 && !centerHistory.front().empty())
                {
                    const vector<Point2f>& oldCenters = centerHistory.front();

                    Point2f old = oldCenters[0];
                    float minDist = (float)norm(groupCenter - old);
                    for (size_t k = 1; k < oldCenters.size(); ++k)
                    {
                        float d = (float)norm(groupCenter - oldCenters[k]);
                        if (d < minDist)
                        {
                            minDist = d;
                            old = oldCenters[k];
                        }
                    }

                    Point2f va((groupCenter.x - old.x) / (5.0f * (float)dt),
                               (groupCenter.y - old.y) / (5.0f * (float)dt));

                    Point2f shift(va.x * 0.1f, va.y * 0.1f);

                    vector<Point> predPlate = {
                        Point(cvRound(tl.x + shift.x), cvRound(tl.y + shift.y)),
                        Point(cvRound(tr.x + shift.x), cvRound(tr.y + shift.y)),
                        Point(cvRound(br.x + shift.x), cvRound(br.y + shift.y)),
                        Point(cvRound(bl.x + shift.x), cvRound(bl.y + shift.y))
                    };
                    polylines(frame, vector<vector<Point>>{predPlate}, true, Scalar(0, 0, 255), 2);
                }
            }
        }

        centerHistory.push_back(groupCenters);
        if (centerHistory.size() > 5) centerHistory.erase(centerHistory.begin());

        imshow("Video", frame);
        int key = waitKey(delay);
        if (key == 27 || key == 'q') break;

        if (key == ' ') paused = !paused;
        while (paused)
        {
            int k = waitKey(30);
            if (k == ' ')
            {
                paused = false;
            }
            else if (k == 27 || k == 'q')
            {
                paused = false;
                quit = true;
            }
        }
        if (quit) break;
    }

    cap.release();
    destroyAllWindows();
    return 0;
}

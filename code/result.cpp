#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <array>
#include <cstdlib>
#include <vector>
#include <string>
using namespace std;
using namespace cv;

struct Bar
{
    Point2f c;
    double area;
};

struct OffsetSample
{
    bool valid = false;
    Point2f L, I1, I2, R;
    double outerHalf = 0.0;
    double innerSpacing = 0.0;
    double ratioInner = 0.0;
    double innerMinusOuterY = 0.0;
};

struct VisPlate
{
    Point2f center;
    array<Point2f, 4> quad;
    double barDist = 0.0;
};

struct PlateSet
{
    array<Point2f, 4> centers;
    double boxW = 0.0;
    double boxH = 0.0;
};

struct FutureRec
{
    bool valid = false;
    PlateSet plates;
};

struct DashData
{
    bool initialized = false;
    long long frame = 0;
    bool hasYolo = false;
    double yoloX = 0.0, yoloY = 0.0, yoloConf = 0.0;
    int visiblePlates = 0;
    bool hasPlateSample = false;
    bool layerKnown = false;
    bool isUpper = false;
    double cx = 0.0, cy = 0.0, theta = 0.0, vx = 0.0, vy = 0.0, omega = 0.0;
    double S = 80.0;
    double stdCx = 0.0, stdCy = 0.0, stdTh = 0.0, stdVx = 0.0, stdVy = 0.0, stdOm = 0.0;
    double plateInnov = -1.0;
    double pred01 = -1.0;
    double outerErr = -1.0;
    long long plateObsCount = 0;
    bool validPred = false;
    double predCx = 0.0, predCy = 0.0, predTheta = 0.0;
    array<Point2f, 4> plateCenters;
    double boxW = 0.0, boxH = 0.0;
    vector<double> speedHist;
    vector<double> omegaHist;
    vector<double> innovHist;
    vector<double> predHist;
};

static vector<Bar> detectBars(const Mat& frame)
{
    Mat hsv, rangeMask, inv;
    cvtColor(frame, hsv, COLOR_BGR2HSV);
    inRange(hsv, Scalar(0, 0, 0), Scalar(179, 255, 134), rangeMask);
    bitwise_not(rangeMask, inv);

    vector<vector<Point>> contours;
    findContours(inv.clone(), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    vector<Bar> bars;
    for (const auto& c : contours)
    {
        double area = contourArea(c);
        if (area < 50 || area > 2000) continue;
        RotatedRect rr = minAreaRect(c);
        float w = rr.size.width, h = rr.size.height;
        float longSide = max(w, h), shortSide = min(w, h);
        if (shortSide < 1.5f || longSide > 100 || longSide / shortSide < 1.5f) continue;
        bars.push_back({rr.center, area});
    }
    sort(bars.begin(), bars.end(), [](const Bar& a, const Bar& b) { return a.c.x < b.c.x; });
    return bars;
}

static vector<VisPlate> detectVisiblePlates(const Mat& frame)
{
    Mat hsv, rangeMask, inv;
    cvtColor(frame, hsv, COLOR_BGR2HSV);
    inRange(hsv, Scalar(0, 0, 0), Scalar(179, 255, 134), rangeMask);
    bitwise_not(rangeMask, inv);

    vector<vector<Point>> contours;
    findContours(inv.clone(), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    struct BarTarget
    {
        Point2f center;
        double area;
    };
    vector<BarTarget> targets;
    for (const auto& c : contours)
    {
        double area = contourArea(c);
        if (area < 150 || area > 1000) continue;
        Rect box = boundingRect(c);
        targets.push_back({Point2f((float)(box.x + box.width / 2), (float)(box.y + box.height / 2)), area});
    }

    int n = (int)targets.size();
    vector<VisPlate> plates;
    if (n < 2) return plates;

    vector<double> minDy(n, 1e9);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            if (i == j) continue;
            double dy = fabs((double)targets[i].center.y - targets[j].center.y);
            if (dy < minDy[i]) minDy[i] = dy;
        }
    }
    vector<double> sortedDy = minDy;
    sort(sortedDy.begin(), sortedDy.end());
    double yThreshold = sortedDy[sortedDy.size() / 2] * 2.0;

    vector<bool> used(n, false);
    for (int i = 0; i < n; ++i)
    {
        if (used[i] || minDy[i] > yThreshold) continue;
        int best = -1;
        double bestDy = yThreshold;
        for (int j = 0; j < n; ++j)
        {
            if (i == j || used[j]) continue;
            double dy = fabs((double)targets[i].center.y - targets[j].center.y);
            if (dy <= bestDy)
            {
                bestDy = dy;
                best = j;
            }
        }
        if (best < 0) continue;
        used[i] = used[best] = true;

        const BarTarget& a = targets[i];
        const BarTarget& b = targets[best];
        double dx = fabs((double)a.center.x - b.center.x);
        if (dx < 68.0 || dx > 97.0) continue;

        Point2f p1 = a.center;
        Point2f p2 = b.center;
        if (p1.x > p2.x) swap(p1, p2);
        Point2f dir = p2 - p1;
        float dist = (float)norm(dir);
        if (dist <= 0.0f) continue;
        Point2f u = dir / dist;
        Point2f nrm(-u.y, u.x);
        float plateArea = (float)((a.area + b.area) / 2.0 * 15.0);
        float halfH = plateArea / dist / 2.0f;

        VisPlate vp;
        vp.center = (p1 + p2) * 0.5f;
        vp.quad = {p1 - nrm * halfH, p2 - nrm * halfH, p2 + nrm * halfH, p1 + nrm * halfH};
        vp.barDist = dx;
        plates.push_back(vp);
    }
    return plates;
}

static OffsetSample findOffsetSample(const vector<Bar>& bars, float ycx, float yw)
{
    OffsetSample out;
    int n = (int)bars.size();
    if (n < 4 || n > 12) return out;

    double epsX = 0.05 * yw;
    double epsY = 0.03 * yw;
    double bestScore = 1e9;
    array<int, 4> bestCombo = {-1, -1, -1, -1};

    for (int a = 0; a < n; ++a)
    for (int b = a + 1; b < n; ++b)
    for (int c = b + 1; c < n; ++c)
    for (int d = c + 1; d < n; ++d)
    {
        const Bar& L = bars[a];
        const Bar& I1 = bars[b];
        const Bar& I2 = bars[c];
        const Bar& R = bars[d];

        double ro = (L.c.x + R.c.x) * 0.5 - ycx;
        double ri = (I1.c.x + I2.c.x) * 0.5 - ycx;
        double dyo = fabs(L.c.y - R.c.y);
        double dyi = fabs(I1.c.y - I2.c.y);

        if (fabs(ro) > epsX || fabs(ri) > epsX || dyo > epsY || dyi > epsY) continue;
        double score = fabs(ro) + fabs(ri) + 0.5 * (dyo + dyi);
        if (score < bestScore)
        {
            bestScore = score;
            bestCombo = {a, b, c, d};
        }
    }
    if (bestCombo[0] < 0) return out;

    const Bar& L = bars[bestCombo[0]];
    const Bar& I1 = bars[bestCombo[1]];
    const Bar& I2 = bars[bestCombo[2]];
    const Bar& R = bars[bestCombo[3]];

    double outerHalf = (R.c.x - L.c.x) * 0.5;
    double innerSpacing = fabs(I2.c.x - I1.c.x);
    if (innerSpacing <= 0) return out;
    double ratio = outerHalf / innerSpacing;
    if (ratio < 1.1 || ratio > 2.0) return out;

    double innerY = (I1.c.y + I2.c.y) * 0.5;
    double outerY = (L.c.y + R.c.y) * 0.5;

    out.valid = true;
    out.L = L.c;
    out.I1 = I1.c;
    out.I2 = I2.c;
    out.R = R.c;
    out.outerHalf = outerHalf;
    out.innerSpacing = innerSpacing;
    out.ratioInner = ratio;
    out.innerMinusOuterY = innerY - outerY;
    return out;
}

static bool ekfUpdate(Mat& X, Mat& P, const Mat& z, const Mat& h, const Mat& H, const Mat& R)
{
    Mat y = z - h;
    Mat S = H * P * H.t() + R;
    Mat K = P * H.t() * S.inv();
    X = X + K * y;
    Mat I = Mat::eye(X.rows, X.rows, CV_64F);
    P = (I - K * H) * P;
    P = 0.5 * (P + P.t());
    if (!isfinite(X.at<double>(0)) || !isfinite(X.at<double>(1)))
        return false;
    X.at<double>(2) = atan2(sin(X.at<double>(2)), cos(X.at<double>(2)));
    return true;
}

static const Scalar UI_BG(16, 20, 26);
static const Scalar UI_CARD(27, 33, 42);
static const Scalar UI_HEAD(36, 44, 56);
static const Scalar UI_BORDER(60, 72, 88);
static const Scalar UI_TEXT(235, 240, 247);
static const Scalar UI_MUTED(150, 164, 180);
static const Scalar UI_GREEN(90, 230, 125);
static const Scalar UI_RED(75, 95, 255);
static const Scalar UI_CYAN(255, 215, 80);
static const Scalar UI_AMBER(65, 200, 255);
static const Scalar UI_MAGENTA(255, 95, 225);
static const Scalar UI_BLUE(255, 175, 95);

static void drawCard(Mat& m, Rect r, const string& title)
{
    rectangle(m, r.tl(), r.br(), UI_CARD, FILLED);
    rectangle(m, r.tl(), r.br(), UI_BORDER, 1);
    rectangle(m, Point(r.x + 1, r.y + 1), Point(r.x + r.width - 1, r.y + 28), UI_HEAD, FILLED);
    line(m, Point(r.x + 1, r.y + 29), Point(r.x + r.width - 1, r.y + 29), UI_BORDER, 1);
    putText(m, title, Point(r.x + 10, r.y + 19), FONT_HERSHEY_SIMPLEX, 0.43, UI_MUTED, 1, LINE_AA);
}

static void drawMiniPlot(Mat& m, Rect r, const vector<double>& hist, double maxAbs, bool symmetric, Scalar color)
{
    rectangle(m, r.tl(), r.br(), Scalar(21, 26, 34), FILLED);
    rectangle(m, r.tl(), r.br(), Scalar(48, 58, 72), 1);
    int n = (int)hist.size();
    if (n == 0) return;

    double range = max(maxAbs, 1e-6);
    double yCenter = symmetric ? r.y + r.height * 0.5 : r.y + r.height - 3.0;
    double halfH = symmetric ? (r.height * 0.5 - 3.0) : (r.height - 6.0);
    if (symmetric)
        line(m, Point(r.x + 1, (int)yCenter), Point(r.x + r.width - 1, (int)yCenter), Scalar(52, 62, 78), 1);
    else
        line(m, Point(r.x + 1, r.y + r.height - 1), Point(r.x + r.width - 1, r.y + r.height - 1), Scalar(52, 62, 78), 1);

    bool hasPrev = false;
    Point prevPt;
    for (int i = 0; i < n; ++i)
    {
        if (hist[i] < 0)
        {
            hasPrev = false;
            continue;
        }
        double x = r.x + 3.0 + (n > 1 ? (double)i / (double)(n - 1) * (r.width - 6.0) : 0.0);
        double val = symmetric ? hist[i] : max(0.0, hist[i]);
        double y = symmetric ? yCenter - val / range * halfH : yCenter - val / range * halfH;
        y = min(max(y, (double)r.y + 2.0), (double)r.y + r.height - 2.0);
        Point pt((int)round(x), (int)round(y));
        if (hasPrev) line(m, prevPt, pt, color, 1, LINE_AA);
        prevPt = pt;
        hasPrev = true;
    }
}

static bool buildFuturePlates(const Mat& X, double S, double predictTime, PlateSet& out)
{
    if (X.empty()) return false;
    double cx = X.at<double>(0), cy = X.at<double>(1), th = X.at<double>(2);
    double vx = X.at<double>(3), vy = X.at<double>(4), om = X.at<double>(5);
    double cxp = cx + vx * predictTime;
    double cyp = cy + vy * predictTime;
    double thp = th + om * predictTime;
    double a = 1.500 * S, b = 1.478 * S;
    out.boxW = S;
    out.boxH = 0.70 * S;
    out.centers[0] = Point2f((float)(cxp + a * sin(thp)), (float)(cyp - 1.330 * S));
    out.centers[1] = Point2f((float)(cxp - a * sin(thp)), (float)(cyp - 1.330 * S));
    out.centers[2] = Point2f((float)(cxp + b * cos(thp)), (float)(cyp - 0.881 * S));
    out.centers[3] = Point2f((float)(cxp - b * cos(thp)), (float)(cyp - 0.881 * S));
    return true;
}

static Mat buildDashboard(const DashData& d)
{
    const int W = 720, H = 540;
    Mat p(H, W, CV_8UC3, UI_BG);

    putText(p, "ARMOR EKF  |  WHOLE-VEHICLE MODEL", Point(16, 25), FONT_HERSHEY_SIMPLEX, 0.62, UI_TEXT, 1, LINE_AA);
    putText(p, format("frame %05lld  |  6-state EKF  |  dt = 1/fps", d.frame),
            Point(16, 45), FONT_HERSHEY_SIMPLEX, 0.38, UI_MUTED, 1, LINE_AA);

    Rect statusRect(W - 182, 10, 168, 30);
    if (d.initialized)
    {
        rectangle(p, statusRect.tl(), statusRect.br(), Scalar(22, 64, 42), FILLED);
        rectangle(p, statusRect.tl(), statusRect.br(), UI_GREEN, 1);
        putText(p, "EKF ACTIVE", Point(statusRect.x + 25, statusRect.y + 21),
                FONT_HERSHEY_SIMPLEX, 0.50, UI_GREEN, 1, LINE_AA);
    }
    else
    {
        rectangle(p, statusRect.tl(), statusRect.br(), Scalar(64, 46, 20), FILLED);
        rectangle(p, statusRect.tl(), statusRect.br(), UI_AMBER, 1);
        putText(p, "WAITING PLATE", Point(statusRect.x + 14, statusRect.y + 21),
                FONT_HERSHEY_SIMPLEX, 0.47, UI_AMBER, 1, LINE_AA);
    }

    Rect rState(14, 56, 342, 140);
    Rect rObs(366, 56, 340, 140);
    Rect rTop(14, 206, 342, 160);
    Rect rPred(366, 206, 340, 160);
    Rect rVel(14, 376, 342, 150);
    Rect rErr(366, 376, 340, 150);

    drawCard(p, rState, "EKF STATE");
    drawCard(p, rObs, "OBSERVATIONS & FIT");
    drawCard(p, rTop, "TOP VIEW  |  PREDICTED ARMORS (0.10 s)");
    drawCard(p, rPred, "0.1 s PREDICTED PLATE CENTERS (px)");
    drawCard(p, rVel, "VELOCITY HISTORY  |  LAST 180 FRAMES");
    drawCard(p, rErr, "ERROR HISTORY  |  PIXELS");

    int lineY = rState.y + 48;
    if (d.initialized)
    {
        double sp = hypot(d.vx, d.vy);
        vector<string> lines = {
            format("center   x=%7.1f   y=%7.1f px", d.cx, d.cy),
            format("yaw      %7.1f deg    scale S=%5.1f px", d.theta * 180.0 / CV_PI, d.S),
            format("vel      vx=%7.1f  vy=%7.1f px/s", d.vx, d.vy),
            format("speed    %7.1f px/s   omega=%6.2f rad/s", sp, d.omega),
            format("std      c=(%.1f,%.1f)  th=%.2f rad  om=%.2f", d.stdCx, d.stdCy, d.stdTh, d.stdOm)
        };
        for (size_t i = 0; i < lines.size(); ++i)
        {
            putText(p, lines[i], Point(rState.x + 12, lineY + (int)i * 19),
                    FONT_HERSHEY_SIMPLEX, 0.40, UI_TEXT, 1, LINE_AA);
        }
    }
    else
    {
        putText(p, "EKF not initialized yet.", Point(rState.x + 12, lineY + 8),
                FONT_HERSHEY_SIMPLEX, 0.45, UI_AMBER, 1, LINE_AA);
        putText(p, "Waiting for a symmetric 4-bar armor frame.", Point(rState.x + 12, lineY + 32),
                FONT_HERSHEY_SIMPLEX, 0.38, UI_MUTED, 1, LINE_AA);
    }

    string layerTxt = "--";
    if (d.hasPlateSample)
        layerTxt = d.layerKnown ? (d.isUpper ? "upper" : "lower") : "unknown";
    vector<string> obsLines = {
        format("frame %05lld  YOLO %s %.2f  vis=%d", d.frame, d.hasYolo ? "ON " : "OFF", d.yoloConf, d.visiblePlates),
        d.hasYolo ? format("car center  (%7.1f, %7.1f)", d.yoloX, d.yoloY) : string("car center  --"),
        format("armor obs   %-7s  S=%.1f px  count=%lld", layerTxt.c_str(), d.S, d.plateObsCount),
        format("offsets     a=%.1f (1.500S)  b=%.1f (1.478S)", 1.500 * d.S, 1.478 * d.S),
        format("innovation  %.1f px   outer check  %.1f px", d.plateInnov, d.outerErr),
        format("0.1s plate prediction error  %.1f px", d.pred01)
    };
    for (size_t i = 0; i < obsLines.size(); ++i)
    {
        Scalar col = UI_TEXT;
        if (i == 4 && d.plateInnov >= 0) col = UI_CYAN;
        if (i == 5 && d.pred01 >= 0) col = UI_GREEN;
        putText(p, obsLines[i], Point(rObs.x + 12, rObs.y + 47 + (int)i * 18),
                FONT_HERSHEY_SIMPLEX, 0.37, col, 1, LINE_AA);
    }

    Point2f scCenter((float)(rTop.x + rTop.width / 2), (float)(rTop.y + 88));
    if (d.initialized && d.validPred)
    {
        for (int i = 0; i < 3; ++i)
            circle(p, scCenter, 8 + i * 13, Scalar(46, 56, 72), 1, LINE_AA);
        line(p, Point((int)(scCenter.x - 52), (int)scCenter.y),
                Point((int)(scCenter.x + 52), (int)scCenter.y), Scalar(58, 70, 88), 1);
        line(p, Point((int)scCenter.x, (int)(scCenter.y - 46)),
                Point((int)scCenter.x, (int)(scCenter.y + 46)), Scalar(58, 70, 88), 1);

        double thp = d.predTheta;
        double a = 1.500 * d.S, b = 1.478 * d.S;
        double maxR = max(a, b);
        double sc = 40.0 / max(maxR, 1.0);
        Point2f u((float)cos(thp), (float)sin(thp));
        Point2f v((float)(-sin(thp)), (float)cos(thp));
        Point2f uax = scCenter + u * (float)(a * sc);
        Point2f ubx = scCenter - u * (float)(a * sc);
        Point2f vax = scCenter + v * (float)(b * sc);
        Point2f vbx = scCenter - v * (float)(b * sc);

        line(p, uax, ubx, UI_AMBER, 2, LINE_AA);
        line(p, vax, vbx, UI_CYAN, 2, LINE_AA);
        line(p, scCenter, scCenter + u * 48.0f, UI_TEXT, 2, LINE_AA);
        circle(p, (Point)uax, 5, UI_AMBER, FILLED);
        circle(p, (Point)ubx, 5, UI_AMBER, FILLED);
        circle(p, (Point)vax, 5, UI_CYAN, FILLED);
        circle(p, (Point)vbx, 5, UI_CYAN, FILLED);
        circle(p, scCenter, 4, UI_GREEN, FILLED);
        putText(p, "A", Point((int)uax.x + 6, (int)uax.y - 4), FONT_HERSHEY_SIMPLEX, 0.30, UI_AMBER, 1, LINE_AA);
        putText(p, "B", Point((int)ubx.x + 6, (int)ubx.y + 10), FONT_HERSHEY_SIMPLEX, 0.30, UI_AMBER, 1, LINE_AA);
        putText(p, "L", Point((int)vax.x + 6, (int)vax.y - 4), FONT_HERSHEY_SIMPLEX, 0.30, UI_CYAN, 1, LINE_AA);
        putText(p, "R", Point((int)vbx.x + 6, (int)vbx.y + 10), FONT_HERSHEY_SIMPLEX, 0.30, UI_CYAN, 1, LINE_AA);
        putText(p, "heading", Point((int)(scCenter.x + u.x * 30 + 3), (int)(scCenter.y + u.y * 30 - 6)),
                FONT_HERSHEY_SIMPLEX, 0.28, UI_MUTED, 1, LINE_AA);
        putText(p, "amber = upper axial +/-a", Point(rTop.x + 14, rTop.y + rTop.height - 13),
                FONT_HERSHEY_SIMPLEX, 0.31, UI_AMBER, 1, LINE_AA);
        putText(p, "cyan  = lower lateral +/-b", Point(rTop.x + 190, rTop.y + rTop.height - 13),
                FONT_HERSHEY_SIMPLEX, 0.31, UI_CYAN, 1, LINE_AA);
    }
    else
    {
        putText(p, "waiting...", Point(rTop.x + 128, rTop.y + 92),
                FONT_HERSHEY_SIMPLEX, 0.50, UI_MUTED, 1, LINE_AA);
    }

    if (d.initialized && d.validPred)
    {
        vector<string> predLines = {
            format("center (%.1f, %.1f)   yaw %.1f deg", d.predCx, d.predCy, d.predTheta * 180.0 / CV_PI),
            format("upper  A(%6.1f,%6.1f)  B(%6.1f,%6.1f)", d.plateCenters[0].x, d.plateCenters[0].y, d.plateCenters[1].x, d.plateCenters[1].y),
            format("lower  A(%6.1f,%6.1f)  B(%6.1f,%6.1f)", d.plateCenters[2].x, d.plateCenters[2].y, d.plateCenters[3].x, d.plateCenters[3].y),
            format("plate box %.1f x %.1f px   dt = 0.10 s", d.boxW, d.boxH),
            format("visible current armor boxes: %d", d.visiblePlates)
        };
        for (size_t i = 0; i < predLines.size(); ++i)
        {
            Scalar col = (i == 0) ? UI_TEXT : (i == 1 ? UI_AMBER : (i == 2 ? UI_CYAN : UI_MUTED));
            putText(p, predLines[i], Point(rPred.x + 12, rPred.y + 50 + (int)i * 20),
                    FONT_HERSHEY_SIMPLEX, 0.37, col, 1, LINE_AA);
        }
    }
    else
    {
        putText(p, "-- waiting for EKF initialization --", Point(rPred.x + 20, rPred.y + 88),
                FONT_HERSHEY_SIMPLEX, 0.42, UI_MUTED, 1, LINE_AA);
    }

    Rect rSpeed(rVel.x + 10, rVel.y + 36, rVel.width - 20, 44);
    Rect rOmega(rVel.x + 10, rVel.y + 92, rVel.width - 20, 44);
    double maxSpeed = 10.0;
    for (double v : d.speedHist) maxSpeed = max(maxSpeed, v);
    maxSpeed *= 1.15;
    drawMiniPlot(p, rSpeed, d.speedHist, maxSpeed, false, UI_GREEN);
    double maxOmega = 5.0;
    for (double v : d.omegaHist) maxOmega = max(maxOmega, fabs(v));
    maxOmega *= 1.15;
    drawMiniPlot(p, rOmega, d.omegaHist, maxOmega, true, UI_AMBER);
    double curSpeed = d.speedHist.empty() ? 0.0 : d.speedHist.back();
    double curOmega = d.omegaHist.empty() ? 0.0 : d.omegaHist.back();
    putText(p, format("speed  %.1f px/s   (scale %.0f)", curSpeed, maxSpeed),
            Point(rSpeed.x + 4, rSpeed.y + 12), FONT_HERSHEY_SIMPLEX, 0.33, UI_GREEN, 1, LINE_AA);
    putText(p, format("omega  %.1f deg/s  (scale +/-%.0f)", curOmega, maxOmega),
            Point(rOmega.x + 4, rOmega.y + 12), FONT_HERSHEY_SIMPLEX, 0.33, UI_AMBER, 1, LINE_AA);

    Rect rPlot(rErr.x + 10, rErr.y + 36, rErr.width - 20, rErr.height - 46);
    double maxErr = 10.0;
    for (double v : d.innovHist) if (v >= 0) maxErr = max(maxErr, v);
    for (double v : d.predHist) if (v >= 0) maxErr = max(maxErr, v);
    maxErr *= 1.15;
    drawMiniPlot(p, rPlot, d.innovHist, maxErr, false, UI_MUTED);
    drawMiniPlot(p, rPlot, d.predHist, maxErr, false, UI_CYAN);
    putText(p, format("innov %.1f px   pred0.1s %.1f px   scale %.0f", d.plateInnov, d.pred01, maxErr),
            Point(rPlot.x + 4, rPlot.y + 12), FONT_HERSHEY_SIMPLEX, 0.33, UI_TEXT, 1, LINE_AA);
    line(p, Point(rErr.x + rErr.width - 130, rErr.y + 14), Point(rErr.x + rErr.width - 112, rErr.y + 14), UI_MUTED, 1);
    putText(p, "innov", Point(rErr.x + rErr.width - 108, rErr.y + 18), FONT_HERSHEY_SIMPLEX, 0.30, UI_MUTED, 1, LINE_AA);
    line(p, Point(rErr.x + rErr.width - 62, rErr.y + 14), Point(rErr.x + rErr.width - 44, rErr.y + 14), UI_CYAN, 2);
    putText(p, "pred", Point(rErr.x + rErr.width - 40, rErr.y + 18), FONT_HERSHEY_SIMPLEX, 0.30, UI_CYAN, 1, LINE_AA);

    return p;
}

int main(int argc, char** argv)
{
    long long maxFrames = -1;
    bool saveMode = false;
    bool noWindow = false;
    string videoArg;
    for (int i = 1; i < argc; ++i)
    {
        string a = argv[i];
        if (a == "--max-frames" && i + 1 < argc) maxFrames = atoll(argv[++i]);
        else if (a == "--save") saveMode = true;
        else if (a == "--no-window") noWindow = true;
        else videoArg = a;
    }

    const string videoName = "2026-12-09_23-27-42_1796830062206667_0000_g1.avi";
    vector<string> candidates;
    if (!videoArg.empty()) candidates.push_back(videoArg);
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

    const string modelName = "train_v1_best_opencv.onnx";
    vector<string> modelCandidates = {
        "models/" + modelName, "../models/" + modelName, "../../models/" + modelName
    };
    dnn::Net net;
    for (const auto& p : modelCandidates)
    {
        ifstream f(p, ios::binary);
        if (!f.good()) continue;
        net = dnn::readNetFromONNX(p);
        if (!net.empty()) break;
    }
    if (net.empty())
    {
        cerr << "无法加载模型，请确认 models/train_v1_best_opencv.onnx 存在" << endl;
        return -1;
    }
    net.setPreferableBackend(dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(dnn::DNN_TARGET_CPU);

    const int inputSize = 640;
    const float scoreThreshold = 0.25f;
    const float nmsThreshold = 0.45f;

    double fps = cap.get(CAP_PROP_FPS);
    if (fps <= 0) fps = 30.0;
    const double dt = 1.0 / fps;
    const int delay = max(1, (int)(1000.0 / fps));
    const int predictFrames = max(1, (int)round(0.1 * fps));

    Mat F = Mat::eye(6, 6, CV_64F);
    F.at<double>(0, 3) = dt;
    F.at<double>(1, 4) = dt;
    F.at<double>(2, 5) = dt;

    Mat Q = Mat::zeros(6, 6, CV_64F);
    Q.at<double>(0, 0) = 0.05;
    Q.at<double>(1, 1) = 0.05;
    Q.at<double>(2, 2) = 1e-4;
    Q.at<double>(3, 3) = 20.0;
    Q.at<double>(4, 4) = 20.0;
    Q.at<double>(5, 5) = 2.0;

    Mat Rcenter = Mat::zeros(2, 2, CV_64F);
    Rcenter.at<double>(0, 0) = 9.0;
    Rcenter.at<double>(1, 1) = 4.0;

    Mat Rplate = Mat::zeros(2, 2, CV_64F);
    Rplate.at<double>(0, 0) = 4.0;
    Rplate.at<double>(1, 1) = 16.0;

    Mat X, P;
    bool initialized = false;
    double lastS = 80.0;
    vector<FutureRec> history;

    DashData dash;
    const int visW = 720, visH = 540;
    const int outFps = 30;

    VideoWriter writer;
    if (saveMode)
    {
        writer.open("result_output.mp4", VideoWriter::fourcc('m', 'p', '4', 'v'), outFps, Size(visW * 2, visH));
        if (!writer.isOpened())
            writer.open("result_output.avi", VideoWriter::fourcc('M', 'J', 'P', 'G'), outFps, Size(visW * 2, visH));
        if (!writer.isOpened())
        {
            cerr << "无法创建输出视频" << endl;
            return -1;
        }
    }

    if (!noWindow)
    {
        namedWindow("EKF Modeling (video | model data)", WINDOW_NORMAL);
        resizeWindow("EKF Modeling (video | model data)", visW * 2, visH);
    }

    Mat frame;
    long long frameIndex = 0;
    bool paused = false;
    bool quit = false;

    while (cap.read(frame))
    {
        if (maxFrames >= 0 && frameIndex >= maxFrames) break;

        double scale = min((double)inputSize / frame.cols, (double)inputSize / frame.rows);
        int newW = (int)round(frame.cols * scale);
        int newH = (int)round(frame.rows * scale);
        int padX = (inputSize - newW) / 2;
        int padY = (inputSize - newH) / 2;

        Mat resized;
        resize(frame, resized, Size(newW, newH));
        Mat canvasIn(inputSize, inputSize, CV_8UC3, Scalar(114, 114, 114));
        resized.copyTo(canvasIn(Rect(padX, padY, newW, newH)));
        Mat blob = dnn::blobFromImage(canvasIn, 1.0 / 255.0, Size(inputSize, inputSize), Scalar(), true, false);
        net.setInput(blob);
        Mat output = net.forward();
        Mat pred = output.reshape(1, output.size[1]);
        int numPred = pred.cols;

        vector<Rect> boxes;
        vector<float> confs;
        vector<Point2f> centers;
        for (int i = 0; i < numPred; ++i)
        {
            float score = pred.at<float>(4, i);
            if (score < scoreThreshold) continue;
            float cx = pred.at<float>(0, i), cy = pred.at<float>(1, i);
            float bw = pred.at<float>(2, i), bh = pred.at<float>(3, i);
            float x = (cx - padX) / (float)scale;
            float y = (cy - padY) / (float)scale;
            float w = bw / (float)scale;
            float h = bh / (float)scale;
            boxes.push_back(Rect(cvRound(x - w / 2.0f), cvRound(y - h / 2.0f), cvRound(w), cvRound(h)));
            confs.push_back(score);
            centers.push_back(Point2f(x, y));
        }

        vector<int> keep;
        dnn::NMSBoxes(boxes, confs, scoreThreshold, nmsThreshold, keep);
        int bestIdx = -1;
        float bestConf = 0.0f;
        for (int idx : keep)
        {
            if (confs[idx] > bestConf)
            {
                bestConf = confs[idx];
                bestIdx = idx;
            }
        }

        OffsetSample offSample;
        if (bestIdx >= 0)
        {
            vector<Bar> bars = detectBars(frame);
            offSample = findOffsetSample(bars, centers[bestIdx].x, (float)boxes[bestIdx].width);
        }
        vector<VisPlate> visPlates = detectVisiblePlates(frame);

        bool layerKnown = false;
        bool isUpper = false;
        if (offSample.valid)
        {
            if (offSample.innerMinusOuterY < -5.0) { layerKnown = true; isUpper = true; }
            else if (offSample.innerMinusOuterY > 5.0) { layerKnown = true; isUpper = false; }
        }

        double Suse = lastS;
        if (offSample.valid) Suse = offSample.innerSpacing;
        else if (bestIdx >= 0) Suse = 0.244 * boxes[bestIdx].width;
        if (Suse > 20.0) lastS = Suse;

        double innovNow = -1.0;
        double outerErrNow = -1.0;
        double pred01ErrNow = -1.0;

        if (!initialized)
        {
            if (bestIdx >= 0 && offSample.valid && layerKnown)
            {
                X = Mat::zeros(6, 1, CV_64F);
                X.at<double>(0) = centers[bestIdx].x;
                X.at<double>(1) = centers[bestIdx].y;
                X.at<double>(2) = isUpper ? 0.0 : (CV_PI / 2.0);
                P = Mat::zeros(6, 6, CV_64F);
                P.at<double>(0, 0) = 25.0;
                P.at<double>(1, 1) = 25.0;
                P.at<double>(2, 2) = 0.2;
                P.at<double>(3, 3) = 40000.0;
                P.at<double>(4, 4) = 40000.0;
                P.at<double>(5, 5) = 25.0;
                initialized = true;
            }
        }
        else
        {
            X = F * X;
            P = F * P * F.t() + Q;

            if (bestIdx >= 0)
            {
                Mat z(2, 1, CV_64F);
                z.at<double>(0) = centers[bestIdx].x;
                z.at<double>(1) = centers[bestIdx].y;
                Mat h = X.rowRange(0, 2).clone();
                Mat H = Mat::zeros(2, 6, CV_64F);
                H.at<double>(0, 0) = 1.0;
                H.at<double>(1, 1) = 1.0;
                ekfUpdate(X, P, z, h, H, Rcenter);
            }

            if (offSample.valid && layerKnown)
            {
                double S = offSample.innerSpacing;
                double a = 1.500 * S, b = 1.478 * S;
                double dyU = -1.330 * S, dyL = -0.881 * S;

                double phase0 = isUpper ? 0.0 : (CV_PI / 2.0);
                double branch = phase0 + round((X.at<double>(2) - phase0) / CV_PI) * CV_PI;
                if (fabs(branch - X.at<double>(2)) > 0.35)
                {
                    X.at<double>(2) = branch;
                    X.at<double>(5) = 0.0;
                    P.at<double>(5, 5) = max(P.at<double>(5, 5), 25.0);
                    P.at<double>(2, 2) = max(P.at<double>(2, 2), 0.05);
                }

                double th = X.at<double>(2);
                double cx = X.at<double>(0), cy = X.at<double>(1);
                Mat z(2, 1, CV_64F);
                z.at<double>(0) = (offSample.I1.x + offSample.I2.x) * 0.5;
                z.at<double>(1) = (offSample.I1.y + offSample.I2.y) * 0.5;
                Mat h(2, 1, CV_64F);
                Mat H = Mat::zeros(2, 6, CV_64F);
                H.at<double>(0, 0) = 1.0;
                H.at<double>(1, 1) = 1.0;
                if (isUpper)
                {
                    h.at<double>(0) = cx + a * sin(th);
                    h.at<double>(1) = cy + dyU;
                    H.at<double>(0, 2) = a * cos(th);
                }
                else
                {
                    h.at<double>(0) = cx + b * cos(th);
                    h.at<double>(1) = cy + dyL;
                    H.at<double>(0, 2) = -b * sin(th);
                }
                double residVal = norm(z - h);
                if (residVal < 60.0)
                {
                    innovNow = residVal;
                    ekfUpdate(X, P, z, h, H, Rplate);
                }
            }

            if (offSample.valid && layerKnown)
            {
                double S = offSample.innerSpacing;
                double a = 1.500 * S, b = 1.478 * S;
                double th = X.at<double>(2);
                double cx = X.at<double>(0);
                double pL, pR;
                if (isUpper)
                {
                    pL = cx - b * cos(th);
                    pR = cx + b * cos(th);
                }
                else
                {
                    pL = cx - a * sin(th);
                    pR = cx + a * sin(th);
                }
                double predLo = min(pL, pR), predHi = max(pL, pR);
                double actLo = min((double)offSample.L.x, (double)offSample.R.x);
                double actHi = max((double)offSample.L.x, (double)offSample.R.x);
                outerErrNow = 0.5 * (fabs(predLo - actLo) + fabs(predHi - actHi));
            }
        }

        FutureRec frec;
        if (initialized)
        {
            frec.valid = true;
            buildFuturePlates(X, lastS, 0.1, frec.plates);
            if (offSample.valid && layerKnown && frameIndex >= predictFrames)
            {
                const FutureRec& past = history[frameIndex - predictFrames];
                if (past.valid)
                {
                    Point2f pObs((offSample.I1.x + offSample.I2.x) * 0.5f,
                                 (offSample.I1.y + offSample.I2.y) * 0.5f);
                    int i0 = isUpper ? 0 : 2;
                    double d0 = norm(pObs - past.plates.centers[i0]);
                    double d1 = norm(pObs - past.plates.centers[i0 + 1]);
                    pred01ErrNow = min(d0, d1);
                }
            }
        }
        history.push_back(frec);

        dash.frame = frameIndex;
        dash.initialized = initialized;
        dash.hasYolo = bestIdx >= 0;
        if (bestIdx >= 0)
        {
            dash.yoloX = centers[bestIdx].x;
            dash.yoloY = centers[bestIdx].y;
            dash.yoloConf = bestConf;
        }
        dash.visiblePlates = (int)visPlates.size();
        dash.hasPlateSample = offSample.valid;
        dash.layerKnown = layerKnown;
        dash.isUpper = isUpper;
        dash.S = lastS;
        dash.plateInnov = innovNow;
        dash.pred01 = pred01ErrNow;
        dash.outerErr = outerErrNow;
        if (offSample.valid && layerKnown) dash.plateObsCount++;

        if (initialized)
        {
            dash.cx = X.at<double>(0);
            dash.cy = X.at<double>(1);
            dash.theta = X.at<double>(2);
            dash.vx = X.at<double>(3);
            dash.vy = X.at<double>(4);
            dash.omega = X.at<double>(5);
            dash.stdCx = sqrt(max(0.0, P.at<double>(0, 0)));
            dash.stdCy = sqrt(max(0.0, P.at<double>(1, 1)));
            dash.stdTh = sqrt(max(0.0, P.at<double>(2, 2)));
            dash.stdVx = sqrt(max(0.0, P.at<double>(3, 3)));
            dash.stdVy = sqrt(max(0.0, P.at<double>(4, 4)));
            dash.stdOm = sqrt(max(0.0, P.at<double>(5, 5)));
            dash.validPred = true;
            dash.predCx = dash.cx + dash.vx * 0.1;
            dash.predCy = dash.cy + dash.vy * 0.1;
            dash.predTheta = dash.theta + dash.omega * 0.1;
            dash.plateCenters = frec.plates.centers;
            dash.boxW = frec.plates.boxW;
            dash.boxH = frec.plates.boxH;
        }
        else
        {
            dash.validPred = false;
        }

        dash.speedHist.push_back(initialized ? hypot(dash.vx, dash.vy) : 0.0);
        dash.omegaHist.push_back(initialized ? dash.omega * 180.0 / CV_PI : 0.0);
        dash.innovHist.push_back(innovNow >= 0 ? innovNow : -1.0);
        dash.predHist.push_back(pred01ErrNow >= 0 ? pred01ErrNow : -1.0);
        if (dash.speedHist.size() > 180)
        {
            dash.speedHist.erase(dash.speedHist.begin());
            dash.omegaHist.erase(dash.omegaHist.begin());
            dash.innovHist.erase(dash.innovHist.begin());
            dash.predHist.erase(dash.predHist.begin());
        }

        Mat vis;
        resize(frame, vis, Size(visW, visH));
        double sX = visW / (double)frame.cols;
        double sY = visH / (double)frame.rows;
        auto VP = [&](float x, float y) { return Point(cvRound(x * sX), cvRound(y * sY)); };

        if (bestIdx >= 0)
        {
            Rect b = boxes[bestIdx];
            rectangle(vis, VP((float)b.x, (float)b.y), VP((float)(b.x + b.width), (float)(b.y + b.height)),
                      Scalar(165, 165, 165), 1);
            circle(vis, VP(centers[bestIdx].x, centers[bestIdx].y), 3, Scalar(165, 165, 165), -1);
        }

        auto drawArmorQuad = [&](const array<Point2f, 4>& quad, Scalar color, int thick)
        {
            Point pts[4];
            for (int k = 0; k < 4; ++k)
                pts[k] = VP(quad[k].x, quad[k].y);
            const Point* pptr[1] = {pts};
            int npts[1] = {4};
            polylines(vis, pptr, npts, 1, true, color, thick, LINE_AA);
        };

        if (!visPlates.empty())
        {
            for (const auto& vp : visPlates)
            {
                drawArmorQuad(vp.quad, Scalar(0, 255, 0), 2);
                circle(vis, VP(vp.center.x, vp.center.y), 4, Scalar(0, 255, 0), -1);
            }
        }
        else if (offSample.valid)
        {
            double S = offSample.innerSpacing;
            int bw = max(6, cvRound(S * sX));
            int bh = max(8, cvRound(0.70 * S * sY));
            Point pc = VP((offSample.I1.x + offSample.I2.x) * 0.5f,
                          (offSample.I1.y + offSample.I2.y) * 0.5f);
            rectangle(vis, Point(pc.x - bw / 2, pc.y - bh / 2),
                      Point(pc.x + bw / 2, pc.y + bh / 2), Scalar(0, 255, 0), 2);
            circle(vis, pc, 4, Scalar(0, 255, 0), -1);
        }

        if (initialized)
        {
            const PlateSet& ps = frec.plates;
            array<Point2f, 4> curCenters;
            if (visPlates.empty())
            {
                int bw = max(6, cvRound(ps.boxW * sX));
                int bh = max(8, cvRound(ps.boxH * sY));
                for (int i = 0; i < 4; ++i)
                {
                    Point c = VP(ps.centers[i].x, ps.centers[i].y);
                    rectangle(vis, Point(c.x - bw / 2, c.y - bh / 2),
                              Point(c.x + bw / 2, c.y + bh / 2), Scalar(0, 0, 255), 2);
                }
            }
            else
            {
                double S = lastS;
                double th = X.at<double>(2);
                double cx = X.at<double>(0), cy = X.at<double>(1);
                double a = 1.500 * S, b = 1.478 * S;
                double dyU = -1.330 * S, dyL = -0.881 * S;
                curCenters[0] = Point2f((float)(cx + a * sin(th)), (float)(cy + dyU));
                curCenters[1] = Point2f((float)(cx - a * sin(th)), (float)(cy + dyU));
                curCenters[2] = Point2f((float)(cx + b * cos(th)), (float)(cy + dyL));
                curCenters[3] = Point2f((float)(cx - b * cos(th)), (float)(cy + dyL));

                for (const auto& vp : visPlates)
                {
                    int bi = 0;
                    double bestD = norm(vp.center - curCenters[0]);
                    for (int k = 1; k < 4; ++k)
                    {
                        double d = norm(vp.center - curCenters[k]);
                        if (d < bestD)
                        {
                            bestD = d;
                            bi = k;
                        }
                    }
                    Point2f shift = ps.centers[bi] - curCenters[bi];
                    array<Point2f, 4> predQuad;
                    for (int k = 0; k < 4; ++k)
                        predQuad[k] = vp.quad[k] + shift;
                    drawArmorQuad(predQuad, Scalar(0, 0, 255), 2);
                }
            }
        }

        rectangle(vis, Point(0, 0), Point(visW, 28), Scalar(0, 0, 0), FILLED);
        putText(vis, format("frame %05lld | green: detected armor | red: predicted +0.1s | gray: YOLO car", frameIndex),
                Point(8, 19), FONT_HERSHEY_SIMPLEX, 0.39, Scalar(235, 235, 235), 1, LINE_AA);

        Mat panel = buildDashboard(dash);
        Mat combined(visH, visW * 2, CV_8UC3);
        vis.copyTo(combined(Rect(0, 0, visW, visH)));
        panel.copyTo(combined(Rect(visW, 0, visW, visH)));
        line(combined, Point(visW, 0), Point(visW, visH), Scalar(85, 95, 110), 1);

        if (saveMode) writer.write(combined);

        if (!noWindow)
        {
            imshow("EKF Modeling (video | model data)", combined);
            int key = waitKey(delay);
            if (key == 27 || key == 'q') break;
            if (key == ' ') paused = !paused;
            while (paused)
            {
                int k = waitKey(30);
                if (k == ' ') paused = false;
                else if (k == 27 || k == 'q') { paused = false; quit = true; }
            }
            if (quit) break;
        }

        frameIndex++;
    }

    if (saveMode) writer.release();
    cap.release();
    destroyAllWindows();
    return 0;
}
